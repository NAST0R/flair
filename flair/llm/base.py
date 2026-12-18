"""Base del layer LLM.

I provider parlano il protocollo OpenAI Chat Completions, quindi la logica vera
vive qui in `OpenAICompatProvider`. Le sottoclassi configurano solo le differenze
(parametro per i token, reasoning model, endpoint). Fa eccezione OpenAI stessa,
che sulla propria API usa la Responses API: cambia il trasporto (v. openai.py e
responses.py), non il contratto — `complete()` restituisce la stessa `LLMResponse`.

Principi:
- I messaggi sono dict in formato OpenAI e NON vengono mai mutati dal provider:
  è l'agente a garantire la crescita append-only (cache del prefisso).
- Il `reasoning_content` (DeepSeek) è restituito a parte; dal protocollo V4, nei
  turni CON tool call va RE-INVIATO nelle richieste successive (l'agente lo mette
  nel messaggio assistant). I provider che non lo accettano lo spogliano qui, a
  request-time, senza mai mutare la cronologia (keeps_reasoning_history).
- Parsing robusto degli argomenti delle tool call (path Windows, doppia codifica).
- Retry con backoff SOLO sugli errori transitori; i 4xx (es. richiesta troppo
  lunga) vengono rilanciati subito perché ritentarli è inutile.
- Streaming opzionale: i delta vengono assemblati nella stessa `LLMResponse`.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import random
import re
import ssl
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from flair.config import price_for

try:  # presente in openai>=1.x
    from openai import BadRequestError
except Exception:  # pragma: no cover
    BadRequestError = Exception  # type: ignore

# Libreria HTTP sotto l'SDK. Durante l'iterazione di uno stream l'SDK NON riavvolge
# i timeout/errori di rete: esce il `ReadTimeout` (o altri TransportError) GREZZO,
# che va trattato come transitorio — altrimenti uno stallo a metà stream sfugge al
# fallback e fa crashare il programma. Dalla 3.0 l'SDK openai è passato da `httpx`
# a `httpx2`, gerarchie di eccezioni SEPARATE (httpx2.TransportError NON è
# httpx.TransportError): si raccolgono i TransportError di TUTTI i moduli presenti,
# così la rete di sicurezza vale su entrambe le generazioni dell'SDK invece di
# smettere di agganciare in silenzio.
_HTTP_MODULES: tuple = ()
for _name in ("httpx", "httpx2"):
    try:
        _HTTP_MODULES += (importlib.import_module(_name),)
    except ImportError:  # pragma: no cover — almeno uno dei due c'è sempre
        pass
httpx = next((m for m in _HTTP_MODULES if m.__name__ == "httpx"), None)  # type: ignore[assignment]
_HTTPX_TRANSIENT: tuple[type[Exception], ...] = tuple(
    m.TransportError for m in _HTTP_MODULES if hasattr(m, "TransportError")
)


def _sdk_http_module():
    """Il modulo HTTP che l'SDK openai INSTALLATO usa davvero (httpx2 dalla 3.0,
    httpx prima). Il client del CA bundle deve venire da QUEL modulo: l'SDK
    costruisce le richieste coi propri tipi e le passa al client che gli diamo,
    quindi mescolare le due generazioni romperebbe il percorso self-signed.
    Si legge il nome legato nel namespace di `openai._base_client` (l'unico posto
    dove l'informazione esiste); se l'introspezione non riesce, si ripiega sul
    primo modulo disponibile — comportamento identico a prima della 3.0."""
    try:
        from openai import _base_client as _bc
        for name in ("httpx2", "httpx"):
            mod = getattr(_bc, name, None)
            if mod is not None and hasattr(mod, "Client"):
                return mod
    except Exception:  # noqa: BLE001 — API privata: se cambia, si ripiega
        pass
    return _HTTP_MODULES[0] if _HTTP_MODULES else None

log = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BACKOFF = (1.0, 2.0, 4.0)
_TRANSIENT: tuple[type[Exception], ...] = (
    APITimeoutError, APIConnectionError, RateLimitError, InternalServerError, *_HTTPX_TRANSIENT,
)

_OVERFLOW_RX = re.compile(
    r"context length|maximum context|context window|too many tokens|"
    r"reduce the (?:length|number)|context_length_exceeded|exceeds the maximum",
    re.IGNORECASE,
)


def is_context_overflow(exc: Exception) -> bool:
    """True se l'eccezione indica un contesto troppo lungo per il modello."""
    return isinstance(exc, BadRequestError) and bool(_OVERFLOW_RX.search(str(exc)))


def parse_tool_args(raw: Any) -> dict:
    """Parsa in modo robusto gli argomenti JSON di una tool call."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}

    # 1. JSON ben formato (il caso normale): non si tocca nulla.
    try:
        result = json.loads(raw)
        if isinstance(result, dict):
            return result
        if isinstance(result, str):  # doppia codifica
            inner = json.loads(result)
            if isinstance(inner, dict):
                return inner
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. JSON malformato: causa dominante = path Windows con backslash singoli.
    #    Convertire tutti i backslash in slash è il recupero più sicuro.
    try:
        result = json.loads(raw.replace("\\", "/"))
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # 3. Ultima risorsa: neutralizza solo i backslash che non formano escape validi.
    valid_after = set('"\\/bfnrtu')
    chars = list(raw)
    for i, c in enumerate(chars):
        if c == "\\":
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt not in valid_after:
                chars[i] = "/"
    try:
        result = json.loads("".join(chars))
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    log.warning("Unparsable tool call arguments: %.120s", raw)
    return {"_raw": raw}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0
    # Costo USD accumulato per-richiesta, coi prezzi del modello che ha davvero
    # servito ogni chiamata (v. OpenAICompatProvider.complete). 0.0 = nessuna
    # attribuzione (provider di test): estimate_cost ricade sull'aggregato.
    cost_usd: float = 0.0
    # Token del prompt SCRITTI in cache da questa richiesta (parte dei cache-miss).
    # Li dichiara solo chi li fattura a parte — OpenAI, da GPT-5.6 in poi.
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.total_tokens + other.total_tokens,
            self.cache_hit_tokens + other.cache_hit_tokens,
            self.cache_miss_tokens + other.cache_miss_tokens,
            self.reasoning_tokens + other.reasoning_tokens,
            self.cost_usd + other.cost_usd,
            self.cache_write_tokens + other.cache_write_tokens,
        )


def _usage_cost(usage: Usage, price_hit: float, price_miss: float, price_out: float) -> float:
    """Formula token→USD. A livello di modulo (non di classe) perché i test la
    innestano su provider fittizi insieme a estimate_cost."""
    # Se il provider riporta la suddivisione cache (anche con miss=0 perché tutto
    # in cache), usa il miss reale; solo quando NESSUN campo è riportato ricadi su
    # prompt_tokens — altrimenti un prompt interamente in cache verrebbe addebitato
    # due volte (a prezzo hit E a prezzo miss).
    reported = usage.cache_hit_tokens or usage.cache_miss_tokens
    miss = usage.cache_miss_tokens if reported else usage.prompt_tokens
    return (
        usage.cache_hit_tokens / 1_000_000 * price_hit
        + (miss + usage.cache_write_tokens * _CACHE_WRITE_PREMIUM) / 1_000_000 * price_miss
        + usage.completion_tokens / 1_000_000 * price_out
    )


# Dove la scrittura in cache è fatturata (OpenAI, da GPT-5.6): 1,25 volte il prezzo
# dell'input ordinario, al posto di quello — non in aggiunta. I token scritti sono
# già contati fra i cache-miss, quindi qui si somma solo il quarto in più.
_CACHE_WRITE_PREMIUM = 0.25

# Chiave, nei messaggi dell'assistente, degli ITEM così come li ha restituiti la
# Responses API (v. responses.py): ragionamento cifrato compreso, vanno rimandati
# identici. È stato di un solo protocollo: gli altri provider la tolgono a
# request-time, come `reasoning_content`.
ITEMS_KEY = "response_items"


@dataclass
class LLMResponse:
    content: str = ""
    reasoning: str = ""          # CoT del reasoning model — NON re-inviare
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None   # "stop" | "length" | "tool_calls" | ...
    # Item grezzi della Responses API da conservare nel messaggio (v. ITEMS_KEY).
    items: list[dict] | None = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


OnDelta = Callable[[str], None]


def _reasoning_piece(obj) -> str:
    """Testo di ragionamento da un delta/messaggio, accettando sia il campo di
    DeepSeek (`reasoning_content`) sia quello dell'ecosistema OpenAI (`reasoning`).
    Stringa vuota se assente o non testuale (es. oggetti strutturati)."""
    val = getattr(obj, "reasoning_content", None)
    if not isinstance(val, str) or not val:
        val = getattr(obj, "reasoning", None)
    return val if isinstance(val, str) else ""


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool = False,
        max_tokens: int | None = None,
        stream: bool = False,
        on_delta: OnDelta | None = None,
        on_reasoning: OnDelta | None = None,
        on_reasoning_delta: OnDelta | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    def estimate_cost(self, usage: Usage, cfg) -> float:
        # Preferisci il costo accumulato per-richiesta (listino del modello REALE
        # di ogni chiamata: con --think / FLAIR_THINK_STEPS=all il turno alterna
        # fast e thinking, e il listino unico sottostimava ~3x i token del pro).
        # Fallback all'aggregato a listino unico per Usage senza attribuzione.
        if usage.cost_usd:
            return usage.cost_usd
        return _usage_cost(usage, cfg.price_cache_hit, cfg.price_cache_miss, cfg.price_output)


class _StreamInterrupted(Exception):
    """Errore transitorio durante lo streaming. Porta l'informazione se del
    contenuto era GIÀ stato emesso via on_delta: in tal caso un fallback
    rigenererebbe la risposta da capo (output sdoppiato a video), quindi va
    propagato l'errore originale invece di ricadere sul non-streaming."""

    def __init__(self, emitted: bool, original: BaseException) -> None:
        super().__init__(str(original))
        self.emitted = emitted
        self.original = original


def _build_http_client(cfg):
    """Client HTTP esplicito SOLO quando serve un CA bundle privato (FLAIR_CA_BUNDLE):
    endpoint self-hosted con certificato self-signed (llama-server --ssl-*) o reti
    con TLS inspection che ri-firmano il traffico. Il certificato deve avere IP o
    hostname dell'endpoint nel subjectAltName. Si costruisce un SSLContext esplicito
    perché httpx >= 0.28 ha rimosso il supporto a SSL_CERT_FILE e a verify=<path>.
    Senza bundle ritorna None: l'SDK crea il suo client di default e il percorso
    resta IDENTICO a prima (zero regressioni). Il timeout è impostato anche qui,
    oltre che sull'SDK, così vale qualunque dei due abbia la precedenza."""
    if not getattr(cfg, "ca_bundle", None):
        return None
    mod = _sdk_http_module()
    if mod is None:  # pragma: no cover — l'SDK porta sempre httpx o httpx2
        raise RuntimeError("FLAIR_CA_BUNDLE requires the HTTP library of the openai SDK "
                           "(httpx, or httpx2 from openai 3.0): reinstall with `pip install -e .`.")
    return mod.Client(verify=_trust_context(str(cfg.ca_bundle)), timeout=cfg.request_timeout)


def _trust_context(bundle: str) -> ssl.SSLContext:
    """Le autorità di cui flair si fida quando è impostato un CA bundle: quelle
    PUBBLICHE più quelle del bundle — IN AGGIUNTA, non al posto.

    `create_default_context(cafile=…)` carica SOLO quel file (misurato: 150
    autorità di default, una sola col bundle). Con il certificato del llama-server
    nel bundle, passare a un endpoint pubblico — `/provider deepseek`, OpenRouter —
    falliva la verifica TLS. Si parte da certifi, cioè da ciò di cui l'SDK si fida
    quando nessun bundle è impostato, così il comportamento senza bundle e quello
    con bundle differiscono solo per le autorità AGGIUNTE. Se certifi mancasse (è
    una dipendenza di httpx, quindi non dovrebbe) si ripiega sull'archivio di sistema."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover
        ctx = ssl.create_default_context()
    ctx.load_verify_locations(cafile=bundle)
    return ctx


# Una richiesta conta come «rielaborata» se i token NON riusati dalla cache sono
# almeno questa quota del prompt E almeno questo numero assoluto: sotto, è il
# normale costo dei messaggi appena aggiunti.
_REPROCESS_MIN_SHARE = 0.5
_REPROCESS_MIN_TOKENS = 5_000


def _fingerprint(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class PrefixWatch:
    """Riconosce quando una richiesta della conversazione principale NON estende la
    precedente — cioè quando il server deve rielaborare il prompt da capo invece di
    riusare la cache — e dice perché.

    In locale è la differenza fra una risposta immediata e minuti di prefill, e le
    cause possibili sono poche: il system prompt è cambiato (la cartella di lavoro
    o la memoria, aggiornate a un confine), l'elenco dei tool è cambiato, la storia è
    stata riscritta (compattazione, potatura, /rewind), oppure nel mezzo è passata
    una richiesta LATERALE — sub-agente, riassunto di ripiego — che su un
    server con un solo slot sostituisce la conversazione in cache. Le prime tre le
    decide flair, la quarta dipende dal server: distinguerle è ciò che serve per
    sapere dove intervenire. Costo: un hash per messaggio, trascurabile rispetto a
    una chiamata al modello."""

    def __init__(self) -> None:
        self._main: dict[str, tuple[str, list[str]]] = {}   # modello → (tool, messaggi)
        self._last_lane = "main"
        self.had_previous = False     # l'ultima richiesta osservata aveva un precedente?

    def observe(self, lane: str, model: str, messages: list[dict], tools,
                isolated: bool) -> str | None:
        previous_lane, self._last_lane = self._last_lane, lane
        if lane != "main":
            return None
        tools_fp = _fingerprint(tools or [])
        fps = [_fingerprint(m) for m in messages]
        before = self._main.get(model)
        self._main[model] = (tools_fp, fps)
        self.had_previous = before is not None
        if before is None:
            return None
        if previous_lane != "main" and not isolated:
            return ("a side request (sub-agent or fallback summary) ran in between: "
                    "on a single-slot local server it replaces the cached conversation "
                    "(see LOCAL_SLOT_MAIN / LOCAL_SLOT_SIDE)")
        old_tools, old = before
        if tools_fp != old_tools:
            return "the tool list changed"
        for i, (a, b) in enumerate(zip(old, fps, strict=False)):
            if a != b:
                if i == 0:
                    return "the system prompt changed (the working folder or the memory was refreshed)"
                return (f"the conversation changed at message {i} of {len(old)} "
                        "(compaction, pruning or /rewind)")
        if len(fps) < len(old):
            return "the conversation got shorter (/rewind or /reset)"
        return None


@contextlib.contextmanager
def side_requests(provider):
    """Marca come LATERALI le richieste fatte dentro il blocco: quelle con un prompt
    diverso dalla conversazione principale (sub-agente, riassunto di ripiego).
    Funziona con qualunque oggetto — un provider finto o None restano intatti —
    perché la firma di `complete()` non cambia."""
    enter = getattr(provider, "_enter_side", None)
    if enter is None:
        yield
        return
    enter()
    try:
        yield
    finally:
        provider._leave_side()


class OpenAICompatProvider(LLMProvider):
    """Provider per qualsiasi backend compatibile OpenAI Chat Completions."""

    token_param: str = "max_tokens"          # OpenAI usa "max_completion_tokens"
    reasoning_regex: re.Pattern | None = None  # match sul nome → reasoning model

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        pc = cfg.active
        self._client = OpenAI(api_key=pc.api_key, base_url=pc.base_url,
                              timeout=cfg.request_timeout, http_client=_build_http_client(cfg))
        # Corsie e sentinella del prefisso (v. PrefixWatch). `prefix_events` raccoglie
        # i motivi per cui, nel turno in corso, il prompt è ripartito da capo: lo
        # legge e lo svuota chi presenta il turno all'utente.
        self._side_depth = 0
        self._lane_lock = threading.Lock()
        self._prefix_watch = PrefixWatch()
        self._cache_reported: set[str] = set()   # modelli per cui l'endpoint dichiara la cache
        self.prefix_events: list[dict] = []

    def is_reasoning_model(self, model: str) -> bool:
        return bool(self.reasoning_regex and self.reasoning_regex.search(model))

    # Il provider accetta `reasoning_content` nei messaggi assistant della
    # cronologia? DeepSeek sì (protocollo thinking V4); default prudente: no —
    # il campo viene rimosso a request-time (copiando SOLO i dict interessati:
    # la cronologia condivisa non viene mai mutata).
    keeps_reasoning_history: bool = False
    # Va conservato anche il ragionamento delle risposte FINALI (senza tool call)?
    # DeepSeek lo ignora nei turni senza tool, quindi no. Un server locale con il
    # «preserve thinking» attivo invece rimette nel prompt ogni blocco di pensiero:
    # se manca quello dell'ultima risposta, il prompt non coincide più con ciò che
    # il server ha appena generato e la sua cache va riportata indietro.
    keeps_final_reasoning: bool = False
    # Le fasce orarie peak/off-peak sono un attributo del listino UFFICIALE
    # DeepSeek: solo quel provider (su quell'endpoint) le attiva. Default: flat.
    banded_pricing: bool = False

    # ── corsie: conversazione principale e richieste laterali ───────────────
    # Contatore e non flag: più `explore` possono girare in parallelo, e la corsia
    # resta laterale finché ANCHE UNO è attivo (l'agente principale, che aspetta i
    # propri tool, in quel momento non fa richieste).
    def _enter_side(self) -> None:
        with self._lane_lock:
            self._side_depth += 1

    def _leave_side(self) -> None:
        with self._lane_lock:
            self._side_depth = max(0, self._side_depth - 1)

    @property
    def lane(self) -> str:
        return "side" if self._side_depth else "main"

    def _apply_lane(self, params: dict, lane: str) -> None:
        """Aggancio per i provider che sanno instradare le corsie (v. LocalProvider)."""

    def _lanes_isolated(self) -> bool:
        """Le richieste laterali NON toccano la cache della conversazione principale?
        Vero per le API ospitate (cache per prefisso, non per slot); un server locale
        lo garantisce solo con due slot distinti configurati."""
        return True

    def _build_params(self, messages, tools, think, max_tokens,
                      tool_choice: str | None = None) -> dict[str, Any]:
        pc = self.cfg.active
        model = pc.think_model if think else pc.model
        # Campi che questo endpoint non conosce: tolti su COPIE dei soli messaggi
        # interessati, mai dalla cronologia.
        drop = {ITEMS_KEY} if self.keeps_reasoning_history else {ITEMS_KEY, "reasoning_content"}
        if any(isinstance(m, dict) and not drop.isdisjoint(m) for m in messages):
            messages = [
                {k: v for k, v in m.items() if k not in drop}
                if isinstance(m, dict) and not drop.isdisjoint(m) else m
                for m in messages
            ]
        params: dict[str, Any] = {"model": model, "messages": messages}
        params[self.token_param] = max_tokens if max_tokens is not None else self.cfg.max_tokens
        if tools:
            params["tools"] = tools
            # "none" = schemi INVIATI ma chiamate vietate: serve a chiedere testo
            # (riassunto di compaction, sintesi finale) SENZA cambiare il prompt
            # renderizzato, quindi senza rompere il prefisso in cache. Togliere
            # l'array `tools` otterrebbe lo stesso divieto pagando un cache-miss.
            params["tool_choice"] = tool_choice or "auto"
        self._apply_reasoning(params, model, think)
        return params

    def _apply_reasoning(self, params: dict, model: str, think: bool) -> None:
        """Parametri di ragionamento e temperatura. Ogni provider ha i suoi; qui c'è
        solo ciò che è standard ovunque."""
        params["temperature"] = self.cfg.active.temperature

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool = False,
        max_tokens: int | None = None,
        stream: bool = False,
        on_delta: OnDelta | None = None,
        on_reasoning: OnDelta | None = None,
        on_reasoning_delta: OnDelta | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        """Esegue la richiesta; se l'endpoint RIFIUTA il ragionamento rimandato
        indietro, riprova una volta senza e smette di mandarlo per il resto della
        sessione. Vale per ogni provider che lo conserva (DeepSeek ufficiale, server
        locali): un endpoint che non conosce il campo non deve far fallire il turno.
        Lo si riconosce dal 400 che nomina il ragionamento; un 400 qualunque si
        propaga com'è. Il ritento parte dagli stessi messaggi — la rimozione avviene
        su copie a request-time — quindi la cronologia non viene toccata."""
        def send() -> LLMResponse:
            return self._request(messages, tools=tools, think=think, max_tokens=max_tokens,
                                 stream=stream, on_delta=on_delta, on_reasoning=on_reasoning,
                                 on_reasoning_delta=on_reasoning_delta, tool_choice=tool_choice)
        try:
            return send()
        except BadRequestError as exc:
            if self.keeps_reasoning_history and "reasoning" in str(exc).lower():
                log.warning("Endpoint rejected the reasoning passback: retrying without it.")
                self.keeps_reasoning_history = False
                self.keeps_final_reasoning = False
                return send()
            raise

    def _request(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool = False,
        max_tokens: int | None = None,
        stream: bool = False,
        on_delta: OnDelta | None = None,
        on_reasoning: OnDelta | None = None,
        on_reasoning_delta: OnDelta | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        params = self._build_params(messages, tools, think, max_tokens, tool_choice)
        lane = self.lane
        self._apply_lane(params, lane)
        hint = self._prefix_watch.observe(lane, params["model"], messages, tools,
                                          self._lanes_isolated())
        watched = lane == "main" and self._prefix_watch.had_previous

        if stream and on_delta is not None:
            try:
                resp = self._complete_stream(params, on_delta, on_reasoning, on_reasoning_delta)
                resp.usage.cost_usd = self._request_cost(resp.usage, params["model"])
                self._note_reprocessing(params["model"], resp.usage, hint, watched)
                return resp
            except _StreamInterrupted as si:
                if si.emitted:
                    # Contenuto già a video: un fallback rigenererebbe da capo →
                    # output sdoppiato. Propaga l'originale (il chiamante lo segnala).
                    raise si.original from None
                log.warning("Streaming failed (%s) before emitting content — falling back to non-streaming",
                            type(si.original).__name__)
            # i non-transitori (es. BadRequest) escono da _complete_stream non incapsulati

        resp = self._normalize(self._call_with_retry(params))
        # In modalità streaming caduta nel fallback: il ragionamento va comunque
        # mostrato (lo emette il provider, non il loop dell'agente).
        if stream and on_reasoning is not None and resp.reasoning:
            on_reasoning(resp.reasoning)
        resp.usage.cost_usd = self._request_cost(resp.usage, params["model"])
        self._note_reprocessing(params["model"], resp.usage, hint, watched)
        return resp

    def _note_reprocessing(self, model: str, usage: Usage, hint: str | None, watched: bool) -> None:
        """Registra una rielaborazione del prompt SOLO quando è misurata: l'endpoint
        dichiara quanti token del prompt ha riusato dalla cache, e qui si guarda quel
        numero. Il motivo dedotto dalla sentinella (`hint`) accompagna la misura come
        indizio, non la sostituisce.

        La versione precedente annunciava «processed from scratch» basandosi sulla
        sola deduzione — la richiesta non estendeva la precedente — e sul campo è
        risultata falsa: due annunci in un turno in cui il server dichiarava il 97%
        di cache. Flair non può sapere cosa il server abbia riusato; il server sì.

        Due cautele contro i falsi allarmi: la misura si crede solo DOPO che
        l'endpoint ha dichiarato almeno una volta dei token in cache per quel modello
        (chi non li dichiara risulterebbe sempre «tutto da rielaborare»), e la prima
        richiesta di una conversazione non conta (non c'è nulla da riusare)."""
        if usage.cache_hit_tokens > 0:
            self._cache_reported.add(model)
        if not watched or model not in self._cache_reported:
            return
        prompt, missed = usage.prompt_tokens, usage.cache_miss_tokens
        if missed < _REPROCESS_MIN_TOKENS or missed < prompt * _REPROCESS_MIN_SHARE:
            return
        self.prefix_events.append({"reprocessed": missed, "prompt": prompt, "reason": hint})

    def _request_cost(self, usage: Usage, model: str) -> float:
        """Costo della SINGOLA richiesta, coi prezzi del modello che l'ha servita
        (gli override FLAIR_PRICE_* mantengono la precedenza, campo per campo).
        Le fasce orarie si applicano solo se il provider compra dal listino che
        le ha (banded_pricing): i terzi prezzano flat anche in ora peak."""
        # `think`: la richiesta è stata servita dal modello thinking dello slot
        # attivo? Serve agli override FLAIR_PRICE_*_THINK (v. config.price_for).
        is_think = bool(model) and model == getattr(self.cfg.active, "think_model", None)
        hit, miss, out = price_for(self.cfg.provider, model,
                                   banded=self.banded_pricing, think=is_think)
        return _usage_cost(usage, hit, miss, out)

    # ── interni ───────────────────────────────────────────────────────────

    def _send(self, params: dict):
        """La chiamata all'endpoint. Unico punto che sa QUALE API si sta parlando."""
        return self._client.chat.completions.create(**params)

    def _call_with_retry(self, params: dict):
        last: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                return self._send(params)
            except _TRANSIENT as exc:
                last = exc
                if attempt < _MAX_RETRIES - 1:
                    wait = _BACKOFF[attempt] + random.uniform(0, 0.5)
                    log.warning("Transient LLM call failed (%d/%d): %s — retrying in %.1fs",
                                attempt + 1, _MAX_RETRIES, type(exc).__name__, wait)
                    time.sleep(wait)
            except Exception:
                raise  # non-transitorio: inutile ritentare
        assert last is not None
        raise last

    def _complete_stream(self, params: dict, on_delta: OnDelta,
                         on_reasoning: OnDelta | None = None,
                         on_reasoning_delta: OnDelta | None = None) -> LLMResponse:
        params = {**params, "stream": True, "stream_options": {"include_usage": True}}

        content: list[str] = []
        reasoning: list[str] = []
        reasoning_emitted = False
        acc: dict[int, dict] = {}
        usage_obj = None
        finish_reason: str | None = None

        def _flush_reasoning() -> None:
            nonlocal reasoning_emitted
            if reasoning and not reasoning_emitted and on_reasoning is not None:
                on_reasoning("".join(reasoning))
            reasoning_emitted = True

        try:
            stream = self._send(params)
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage_obj = chunk.usage
                if not getattr(chunk, "choices", None):
                    continue
                if getattr(chunk.choices[0], "finish_reason", None):
                    finish_reason = chunk.choices[0].finish_reason
                delta = chunk.choices[0].delta
                rc = _reasoning_piece(delta)
                if rc:
                    reasoning.append(rc)
                    # Feedback vivo: il pezzo appena arrivato, così la CLI può mostrare
                    # progresso durante fasi di pensiero lunghe (effort max: anche 10k+
                    # char). Il contratto di on_reasoning NON cambia: blocco intero,
                    # una volta sola, al flush (i pannelli vogliono il testo completo).
                    if on_reasoning_delta is not None:
                        on_reasoning_delta(rc)
                piece = getattr(delta, "content", None)
                if piece:
                    _flush_reasoning()  # il ragionamento (arrivato prima) va mostrato prima della risposta
                    content.append(piece)
                    on_delta(piece)
                tcs = getattr(delta, "tool_calls", None) or []
                if tcs:
                    _flush_reasoning()  # anche se non c'è testo, mostra il ragionamento prima dei tool
                for tcd in tcs:
                    slot = acc.setdefault(tcd.index, {"id": None, "name": None, "args": ""})
                    if getattr(tcd, "id", None):
                        slot["id"] = tcd.id
                    fn = getattr(tcd, "function", None)
                    if fn:
                        if getattr(fn, "name", None):
                            slot["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            slot["args"] += fn.arguments
        except _TRANSIENT as exc:
            # Timeout/errore di rete durante lo streaming: segnaliamo al chiamante se
            # avevamo già emesso contenuto (→ niente fallback, sarebbe sdoppiato).
            raise _StreamInterrupted(bool(content), exc) from exc

        _flush_reasoning()  # ragionamento senza testo né tool: emettilo comunque a fine stream

        tool_calls = [
            ToolCall(id=s["id"] or f"call_{i}", name=s["name"], arguments=parse_tool_args(s["args"]))
            for i, s in sorted(acc.items()) if s["name"]
        ]
        return LLMResponse(content="".join(content), reasoning="".join(reasoning),
                           tool_calls=tool_calls, usage=self._usage(usage_obj),
                           finish_reason=finish_reason)

    def _normalize(self, resp) -> LLMResponse:
        choice = resp.choices[0]
        msg = choice.message
        tool_calls: list[ToolCall] = []
        for tc in (msg.tool_calls or []):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            tool_calls.append(ToolCall(id=tc.id, name=fn.name, arguments=parse_tool_args(fn.arguments)))
        return LLMResponse(
            content=msg.content or "",
            reasoning=_reasoning_piece(msg),
            tool_calls=tool_calls,
            usage=self._usage(resp.usage),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    @staticmethod
    def _usage(u) -> Usage:
        if not u:
            return Usage()
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            total_tokens=getattr(u, "total_tokens", 0) or 0,
        )
        hit = getattr(u, "prompt_cache_hit_tokens", None)
        miss = getattr(u, "prompt_cache_miss_tokens", None)
        if hit is not None or miss is not None:
            usage.cache_hit_tokens = hit or 0
            usage.cache_miss_tokens = miss or 0
        else:
            details = getattr(u, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) if details else 0
            usage.cache_hit_tokens = cached or 0
            usage.cache_miss_tokens = (usage.prompt_tokens or 0) - (cached or 0)
            usage.cache_write_tokens = (getattr(details, "cache_write_tokens", 0) if details else 0) or 0
        cdet = getattr(u, "completion_tokens_details", None)
        if cdet is not None:
            usage.reasoning_tokens = getattr(cdet, "reasoning_tokens", 0) or 0
        return usage
