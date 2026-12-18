"""Configurazione centralizzata.

Una `Config` costruita da variabili d'ambiente (.env). I parametri specifici di
ciascun provider vivono in `ProviderConfig` annidate. Aggiunge: finestra di
contesto e soglie di compaction, streaming, logging di sessione, prezzi
per-modello e chiavi per la ricerca web.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from .permissions import Permissions, parse_rules

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv assente: si usano le env già presenti
    pass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# Host che parlano il protocollo first-party DeepSeek (passback del reasoning,
# thinking via extra_body, listino a fasce orarie). Tutti gli altri endpoint
# OpenAI-compatibili che servono i pesi DeepSeek ricevono il profilo standard.
_FIRST_PARTY_HOSTS = ("api.deepseek.com",)


def deepseek_first_party(base_url: str | None) -> bool:
    """True se l'endpoint parla il protocollo first-party DeepSeek. Dedotto
    dall'HOST dell'URL (match esatto sull'hostname, MAI substring: un proxy
    ostile 'api.deepseek.com.evil.io' non deve passare), con override esplicito
    FLAIR_DEEPSEEK_FIRST_PARTY=true|false (default: auto). L'override copre ciò
    che la deduzione non può conoscere — un endpoint ufficiale futuro non ancora
    in lista, o un reverse-proxy interno davanti all'API ufficiale — così un
    eventuale cambio di dominio si risolve con una riga di .env, zero codice."""
    override = os.getenv("FLAIR_DEEPSEEK_FIRST_PARTY", "auto").strip().lower()
    if override in ("true", "1", "yes"):
        return True
    if override in ("false", "0", "no"):
        return False
    host = (urlparse(base_url or "").hostname or "").lower()
    return host in _FIRST_PARTY_HOSTS


def openai_uses_responses(base_url: str | None) -> bool:
    """True se le richieste a OpenAI vanno sulla Responses API. Sull'API ufficiale è
    l'unica che dà ai modelli attuali le tool call insieme al ragionamento (da
    GPT-5.4 la Chat Completions non le combina più, e alcuni GPT-6 lì non accettano
    tool affatto). Un altro host dietro OPENAI_BASE_URL — proxy, Azure, un servizio
    compatibile — in genere parla solo Chat Completions: come per DeepSeek si deduce
    dall'HOST, con override esplicito OPENAI_API=responses|chat (default: auto)."""
    override = os.getenv("OPENAI_API", "auto").strip().lower()
    if override in ("responses", "chat"):
        return override == "responses"
    host = (urlparse(base_url or "").hostname or "").lower()
    return host in ("", "api.openai.com")


def _model_key(model: str) -> str:
    """Chiave di listino dal nome modello: gli slug dei reseller portano prefisso
    vendor e maiuscole ('deepseek-ai/DeepSeek-V4-Flash-0731') — si normalizza
    all'ultimo segmento minuscolo; il match per prefisso digerisce da solo i
    suffissi di versione (-0731, -0813)."""
    return model.rsplit("/", 1)[-1].strip().lower()


# Prezzi indicativi (USD per 1M token: cache-hit, input/cache-miss, output).
# Sono STIME e cambiano spesso: servono solo a mostrare un costo approssimato e
# sono sovrascrivibili via env (FLAIR_PRICE_*). Match per prefisso del nome.
#
# Dal 2026-08-16 (16:00 UTC) l'API ufficiale DeepSeek fattura per FASCE ORARIE:
# questa tabella è il listino OFF-PEAK (la base); le varianti PEAK (= 2x) vivono
# in MODEL_PRICING_PEAK e vengono selezionate da resolve_pricing in base all'ora
# UTC della richiesta. I listini senza fasce (OpenAI, local) restano piatti.
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    # DeepSeek (USD/1M: cache-hit, input, output), listino OFF-PEAK.
    # Fonte: api-docs.deepseek.com/quick_start/pricing (verificati 2026-09-20).
    # `deepseek-flash` è il nome canonico, servito da DeepSeek-V4.1-Flash (l'unico
    # dei due che vede le immagini); `deepseek-v4-pro` è il reasoner, prezzo
    # invariato. I nomi legacy — deepseek-v4-flash, la variante vision-exp e i due
    # alias storici — sono ancora accettati ma i modelli dietro sono RITIRATI: le
    # richieste vengono servite da V4.1-Flash e fatturate al prezzo Flash, quindi
    # qui condividono lo stesso listino invece di conservare i numeri vecchi.
    "deepseek-flash": (0.003, 0.15, 0.6),
    "deepseek-v4-pro": (0.022, 0.66, 1.98),
    "deepseek-v4-flash": (0.003, 0.15, 0.6),
    "deepseek-chat": (0.003, 0.15, 0.6),
    "deepseek-reasoner": (0.003, 0.15, 0.6),
    "deepseek-v4": (0.003, 0.15, 0.6),
    # OpenAI (USD/1M: input in cache, input, output), fascia Standard, contesto
    # fino a 272K token (oltre, input ×2 e output ×1,5: non modellato).
    # Fonte: developers.openai.com/api/docs/pricing (verificati 2026-12-14).
    # Da GPT-5.6 la SCRITTURA in cache costa 1,25× l'input: v. llm/base.py.
    # Solo modelli a listino oggi: gpt-5 / gpt-5-mini / gpt-5-nano e la serie o
    # sono stati spenti; gpt-4.1 e gpt-4o lo saranno il 2027-01-14.
    "gpt-6.3-astra": (0.40, 8.00, 40.0),
    "gpt-6.2-astra": (0.40, 8.00, 40.0),
    "gpt-6-astra": (1.00, 10.0, 50.0),
    "gpt-6.2-sol": (0.10, 2.00, 10.0),
    "gpt-6.1-sol": (0.10, 2.00, 10.0),
    "gpt-6-sol": (0.20, 2.00, 10.0),
    "gpt-6.1-terra": (0.05, 1.00, 5.00),
    "gpt-6-luna": (0.01, 0.10, 0.50),
    "gpt-5.6-sol": (0.50, 5.00, 30.0),
    "gpt-5.6-terra": (0.20, 2.00, 12.0),
    "gpt-5.6-luna": (0.02, 0.20, 1.20),
    "gpt-5.5-pro": (30.0, 30.0, 180.0),   # nessuno sconto cache sul tier Pro
    "gpt-5.5": (0.50, 5.00, 30.0),
    "gpt-5.4-pro": (30.0, 30.0, 180.0),
    "gpt-5.4-nano": (0.02, 0.20, 1.25),
    "gpt-5.4-mini": (0.075, 0.75, 4.50),
    "gpt-5.4": (0.25, 2.50, 15.0),
    "gpt-5.2": (0.175, 1.75, 14.0),
    "gpt-5.1": (0.125, 1.25, 10.0),
    "gpt-4.1-mini": (0.10, 0.40, 1.60),
    "gpt-4.1": (0.50, 2.00, 8.00),
    "gpt-4o-mini": (0.075, 0.15, 0.60),
    "gpt-4o": (1.25, 2.50, 10.0),
}
# Varianti PEAK (esattamente 2x l'off-peak, dal listino ufficiale). Solo i
# listini a fasce hanno una voce qui; chi manca resta piatto in ogni ora.
# Nota: vale per l'API ufficiale — i reseller (OpenRouter e simili) usano nomi
# con prefisso vendor che non matchano queste chiavi, e correttamente ricadono
# sul fallback piatto del provider.
MODEL_PRICING_PEAK: dict[str, tuple[float, float, float]] = {
    "deepseek-flash": (0.006, 0.3, 1.2),
    "deepseek-v4-pro": (0.044, 1.32, 3.96),
    "deepseek-v4-flash": (0.006, 0.3, 1.2),
    "deepseek-chat": (0.006, 0.3, 1.2),
    "deepseek-reasoner": (0.006, 0.3, 1.2),
    "deepseek-v4": (0.006, 0.3, 1.2),
}
_PROVIDER_FALLBACK = {
    "deepseek": (0.003, 0.15, 0.6),       # off-peak flash
    "openai": (0.01, 0.10, 0.50),         # gpt-6-luna
    "local": (0.0, 0.0, 0.0),   # inference locale: il costo vero è la bolletta
}
_PROVIDER_FALLBACK_PEAK = {
    "deepseek": (0.006, 0.3, 1.2),
}

# Fasce peak del listino DeepSeek, [inizio, fine) in ore UTC. Definite in UTC
# dal listino ufficiale — quindi immuni all'ora legale per costruzione (in
# Italia: 03-06 e 08-12 col DST estivo, un'ora prima in inverno). Valgono dal
# LUNEDÌ al VENERDÌ: weekend interamente off-peak.
_PEAK_RANGES_UTC: tuple[tuple[int, int], ...] = ((1, 4), (6, 10))
# Il listino esclude dalle fasce alte anche i festivi cinesi. NON sono modellati
# di proposito: servirebbe una tabella di date che invecchia ogni anno, e l'errore
# che resta è sempre per ECCESSO (si stima il doppio del vero in quei pochi
# giorni), mai per difetto — preferibile a un calendario silenziosamente scaduto.


def is_peak_hour(when: datetime | None = None) -> bool:
    """True se `when` (default: adesso) cade nelle fasce peak DeepSeek: orario UTC
    nelle finestre alte E giorno feriale. I datetime naive sono interpretati come
    UTC; quelli aware vengono convertiti. Nel weekend è sempre off-peak — prima si
    guardava la sola ora, e il sabato mattina la stima raddoppiava a torto."""
    now = when if when is not None else datetime.now(timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc)
    if now.weekday() >= 5:            # 5 = sabato, 6 = domenica
        return False
    return any(a <= now.hour < b for a, b in _PEAK_RANGES_UTC)


def resolve_pricing(provider: str, model: str, when: datetime | None = None,
                    banded: bool = True) -> tuple[float, float, float]:
    """Listino per (provider, modello) nell'istante `when` (default: adesso).
    Match per prefisso più lungo sul nome NORMALIZZATO (gli slug vendor dei
    reseller agganciano la famiglia giusta). `banded` dice se il chiamante compra
    dall'API ufficiale DeepSeek: le fasce peak/off-peak sono un attributo di QUEL
    listino — i terzi prezzano flat e passano False (lo decide il provider dal
    proprio endpoint), altrimenti in peak la stima raddoppierebbe a torto."""
    m = _model_key(model)
    best_key: str | None = None
    best_len = -1
    for key in MODEL_PRICING:
        if m.startswith(key) and len(key) > best_len:
            best_key, best_len = key, len(key)
    peak = banded and is_peak_hour(when)
    if best_key is not None:
        if peak and best_key in MODEL_PRICING_PEAK:
            return MODEL_PRICING_PEAK[best_key]
        return MODEL_PRICING[best_key]
    if peak and provider in _PROVIDER_FALLBACK_PEAK:
        return _PROVIDER_FALLBACK_PEAK[provider]
    return _PROVIDER_FALLBACK.get(provider, _PROVIDER_FALLBACK["deepseek"])


def price_for(provider: str, model: str, when: datetime | None = None,
              banded: bool = True, think: bool = False) -> tuple[float, float, float]:
    """Prezzi effettivi per UNA richiesta: listino del modello indicato nella
    fascia oraria corrente (se `banded`), con gli override env sempre vincenti
    campo per campo. Catena, dal meno al più specifico: listino (band-aware) <
    FLAIR_PRICE_* < FLAIR_PRICE_*_PEAK (solo in fascia alta e su listini a fasce)
    < FLAIR_PRICE_*_THINK (solo per le richieste servite dal modello thinking).

    Il gradino _THINK esiste per un caso reale: con fast e thinking pinnati su host
    TERZI diversi — dove il listino interno non aggancia e gli override sono
    obbligatori — un tris unico prezzava i turni --think coi numeri del flash,
    sbagliando di un ordine di grandezza. Senza le variabili _THINK impostate il
    comportamento è identico a prima."""
    hit, miss, out = resolve_pricing(provider, model, when, banded=banded)
    hit = _float("FLAIR_PRICE_CACHE_HIT", hit)
    miss = _float("FLAIR_PRICE_CACHE_MISS", miss)
    out = _float("FLAIR_PRICE_OUTPUT", out)
    if banded and is_peak_hour(when):
        hit = _float("FLAIR_PRICE_CACHE_HIT_PEAK", hit)
        miss = _float("FLAIR_PRICE_CACHE_MISS_PEAK", miss)
        out = _float("FLAIR_PRICE_OUTPUT_PEAK", out)
    if think:
        hit = _float("FLAIR_PRICE_CACHE_HIT_THINK", hit)
        miss = _float("FLAIR_PRICE_CACHE_MISS_THINK", miss)
        out = _float("FLAIR_PRICE_OUTPUT_THINK", out)
    return (hit, miss, out)


# Nomi dei file di istruzioni di progetto caricati nel prompt dell'agente.
PROJECT_INSTRUCTION_FILES = ("AGENTS.md", "FLAIR.md", "CLAUDE.md", ".flair.md")


@dataclass
class ProviderConfig:
    api_key: str
    model: str            # modello "veloce" per il loop a tool (non-thinking)
    think_model: str      # modello "thinking" usato quando serve ragionare
    base_url: str | None = None
    temperature: float = 0.0
    reasoning_effort: str | None = None  # profondità per --think (deepseek: high|max; openai: low…max)
    # Opt-in: profondità del ragionamento del modello VELOCE, nel loop normale.
    # None = nessun parametro, vale il default del modello lato server.
    fast_reasoning_effort: str | None = None
    # OpenAI, Responses API: riassunto del ragionamento da mostrare (auto|concise|
    # detailed). None = non richiesto: il ragionamento resta opaco.
    reasoning_summary: str | None = None
    # L'endpoint accetta immagini (content multipart OpenAI-style)? Esplicito
    # per-slot, MAI dedotto: solo chi gestisce l'endpoint sa se il server ha
    # l'encoder visivo caricato (es. llama-server con --mmproj). Default: no.
    vision: bool = False


@dataclass
class Config:
    provider: str
    deepseek: ProviderConfig
    openai: ProviderConfig
    local: ProviderConfig | None = None   # server locale OpenAI-compatibile (llama-server e simili)

    # Generazione
    max_tokens: int = 8000
    request_timeout: int = 300
    stream: bool = True
    # Bundle CA privato (PEM) per la verifica TLS di QUALSIASI provider: endpoint
    # self-hosted con certificato self-signed (llama-server --ssl-*) o reti con
    # TLS inspection che ri-firmano il traffico. Sostituisce SSL_CERT_FILE, che
    # httpx >= 0.28 non onora più. None = trust di default (certifi), invariato.
    ca_bundle: Path | None = None

    # Loop agentico
    max_steps: int = 60
    explorer_max_steps: int = 20
    # Con --think: 'first' (default) = modello thinking solo alla mossa d'apertura,
    # poi il loop prosegue sul veloce; 'all' = thinking per TUTTO il turno (ha
    # senso col passback del reasoning: ogni step eredita il filo). Opt-in.
    think_steps: str = "first"
    # Esecuzione concorrente dei tool: quando il modello emette più tool call in un
    # turno e sono TUTTE non distruttive (read-only), vengono eseguite in parallelo
    # (latenza ridotta su letture/ricerche/explore). I batch con tool distruttivi, o
    # singoli, restano sequenziali. L'output è identico (stesso ordine): cambia solo la
    # velocità. parallel_tools=False forza il vecchio comportamento sequenziale.
    parallel_tools: bool = True
    parallel_tools_max_workers: int = 8     # tetto di thread per batch (evita di saturare la rete)

    # Gestione del contesto (compaction)
    context_window: int = 120_000
    compact_threshold_ratio: float = 0.75   # compatta oltre questa frazione della finestra
    compact_keep_recent: int = 8            # messaggi recenti tenuti integri
    compact_summary_max_tokens: int = 2000
    compact_prune: bool = True              # stadio 0: pota gli output di tool superati prima del riassunto
    # Immagini (view_image / /img): lato massimo in px oltre cui ridimensionare
    # PRIMA dell'invio (richiede Pillow, opzionale: senza, si invia com'è) e stima
    # token per immagine usata dal contatore di contesto — il costo vero lo decide
    # l'encoder del server e torna nell'usage; questa serve solo alla compaction.
    image_max_side: int = 1536
    image_token_estimate: int = 1200
    # Calibrazione della stima del contesto sui prompt_tokens reali (v.
    # core/agent.py). False = stima statica chars//4, comportamento pre-esistente.
    context_calibration: bool = True

    # Job in background (run_background / job): tetti e tempi. Esistono perché un
    # processo lungo e loquace, senza limiti, mangia RAM e contesto — e perché un
    # job dimenticato non deve restare vivo per sempre.
    bg_max_jobs: int = 8              # job contemporanei per sessione
    bg_buffer_chars: int = 262_144    # output conservato per job (ring: si scarta il più vecchio)
    bg_max_wait: int = 30             # tetto di wait_seconds su job(check)
    bg_start_grace: float = 1.5       # attesa allo start: un comando che muore subito lo dice subito
    bg_stop_grace: float = 3.0        # tra la terminazione gentile e quella forzata
    bg_max_lifetime: int = 3600       # oltre, il job viene chiuso alla prima interazione utile
    bg_keep_finished: int = 5         # job CONCLUSI trattenuti: oltre, i più vecchi escono dalla lista

    # Avviso quando il contesto si avvicina alla SOGLIA DI COMPATTAZIONE (non alla
    # finestra): frazione della soglia oltre la quale avvisare una volta per turno.
    # Serve a poter chiedere all'agente un riassunto PRIMA che la compattazione
    # scatti da sola — utile soprattutto in locale, dove è lenta. 0 = nessun avviso.
    context_warn_ratio: float = 0.85
    # Far vedere ANCHE AL MODELLO quanto contesto resta (e l'avviso di soglia), così
    # può decidere da sé quando consolidare ciò che ha scoperto. False = solo a
    # schermo per l'umano, cioè il comportamento pre-esistente.
    context_tell_model: bool = False

    # Controllo dopo ogni edit di un file (v. tools/post_edit.py): comando con
    # `{path}` (o il path in coda), eseguito sul file appena modificato; l'output
    # entra nel risultato del tool SOLO se fallisce. Vuoto = nessun controllo.
    # Slot di llama-server per le due corsie (v. LocalProvider._apply_lane): la
    # conversazione principale e le richieste laterali (sub-agente, riassunto di
    # ripiego). None = non inviare `id_slot`, lascia scegliere al server.
    # Il provider locale rimanda al server il ragionamento dei passi precedenti
    # (v. LocalProvider). Spento, ogni passo riparte dai soli artefatti visibili.
    local_keep_reasoning: bool = True
    local_slot_main: int | None = None
    local_slot_side: int | None = None

    post_edit_cmd: str = ""
    post_edit_glob: str = "*"         # uno o più pattern separati da virgola (es. "*.py,*.pyi")

    # Isteresi dello stadio 0: la potatura da sola evita il riassunto SOLO se porta
    # il contesto sotto soglia con questo margine (frazione della finestra). La
    # mutazione ha comunque rotto il prefisso in cache: uscire a ridosso della
    # soglia significherebbe ricascarci in pochi step e pagare una SECONDA rottura
    # ravvicinata — a quel punto conviene compattare subito, nello stesso respiro.
    prune_hysteresis_ratio: float = 0.10

    # Filesystem / tool
    root: Path = Path(".")
    # Perimetro dei tool sui file (v. tools/fs.py). Le scritture (write/edit/
    # multi_edit/move) restano dentro la cartella di lavoro; le letture valgono
    # ovunque, salvo chiuderle anch'esse lì dentro per un'esecuzione non presidiata.
    confine_writes: bool = True
    confine_reads: bool = False
    # Gruppo «desktop»: aprire applicazioni, file e URL, appunti, ricerca nelle
    # cartelle dell'utente. A False quei tool non esistono (utile su un server).
    desktop_tools: bool = True
    read_file_max_chars: int = 12000
    grep_max_chars: int = 6000
    command_max_chars: int = 8000
    repomap_max_chars: int = 8000
    list_dir_max_entries: int = 200
    search_max_results: int = 80
    search_max_scanned: int = 200_000

    # Ricerca web
    tavily_api_key: str | None = None
    web_max_results: int = 5

    # Osservabilità
    log_dir: Path | None = None
    cost_warn: float = 0.0                  # avviso quando il costo sessione supera questa soglia (USD); 0 = off
    session_dir: Path | None = None         # dove salvare/riprendere le sessioni
    # Memoria di sessione: fatti durevoli iniettati nel system prompt (prefisso
    # stabile → cache) e persistiti come sidecar accanto al JSON di sessione.
    # Vuota non inietta nulla; a False il tool `remember` non esiste proprio.
    memory_enabled: bool = True
    memory_max_chars: int = 4000            # tetto DURO del blocco memoria (~1k token)

    # Sicurezza
    auto_approve: bool = False
    read_only: bool = False                 # esecuzione non presidiata: nessun tool distruttivo
    # Regole di permesso (v. flair/permissions.py) e modalità senza umano: ciò che
    # nessuna regola permette viene RIFIUTATO — e l'agente prosegue — invece di
    # fermare l'esecuzione alla prima conferma che nessuno può dare.
    permissions: Permissions = field(default_factory=Permissions)
    unattended: bool = False
    # Hook: comandi eseguiti in punti fissi del ciclo (v. flair/hooks.py).
    hook_pre_tool: str = ""
    hook_post_tool: str = ""
    hook_stop: str = ""
    max_cost: float = 0.0                   # tetto HARD di costo sessione (USD); 0 = nessun limite

    # Pricing (stima di costo, risolto dal modello veloce attivo)
    price_cache_hit: float = 0.028
    price_cache_miss: float = 0.28
    price_output: float = 0.42

    @property
    def active(self) -> ProviderConfig:
        if self.provider == "local" and self.local is not None:
            return self.local
        return self.deepseek if self.provider == "deepseek" else self.openai

    @property
    def compact_threshold(self) -> int:
        """Token oltre i quali scatta la compattazione automatica. UNICA fonte di
        questo numero: compattazione, contatore a schermo e nota al modello lo
        leggono da qui (prima i due contatori lo ricalcolavano a mano, con un
        arrotondamento diverso). `max(1, …)` protegge chi ci divide sopra."""
        return max(1, int(self.context_window * self.compact_threshold_ratio))

    def refresh_pricing(self) -> None:
        """Riallinea i prezzi al modello attivo; gli override via env (anche di un
        singolo campo) hanno la precedenza. NOTA: è uno snapshot della fascia
        oraria del momento — serve solo da fallback per Usage senza attribuzione;
        il costo autorevole è quello per-richiesta (price_for a request-time)."""
        hit, miss, out = resolve_pricing(
            self.provider, self.active.model,
            banded=(self.provider != "deepseek" or deepseek_first_party(self.deepseek.base_url)))
        self.price_cache_hit = _float("FLAIR_PRICE_CACHE_HIT", hit)
        self.price_cache_miss = _float("FLAIR_PRICE_CACHE_MISS", miss)
        self.price_output = _float("FLAIR_PRICE_OUTPUT", out)

    def validate(self) -> None:
        if self.provider not in ("deepseek", "openai", "local"):
            raise RuntimeError(f"Invalid provider: {self.provider} (use 'deepseek', 'openai' or 'local').")
        if self.provider != "local" and not self.active.api_key:
            key_name = "DEEPSEEK_API_KEY" if self.provider == "deepseek" else "OPENAI_API_KEY"
            raise RuntimeError(
                f"{key_name} missing. Create a .env file (see .env.example) "
                "or export the environment variable."
            )
        if not self.root.exists():
            raise RuntimeError(f"FLAIR_ROOT does not exist: {self.root}")
        if self.ca_bundle is not None and not self.ca_bundle.is_file():
            raise RuntimeError(f"FLAIR_CA_BUNDLE does not exist: {self.ca_bundle}")
        # Combinazioni IMPOSSIBILI, non semplicemente insolite: meglio un fail-fast
        # con il rimedio nel messaggio che scoprirlo a metà sessione (o non scoprirlo,
        # come per una finestra più piccola del tetto di output — dove il prompt non
        # ha spazio per esistere e il modello tronca a metà generazione).
        if self.context_window <= 0:
            raise RuntimeError(f"FLAIR_CONTEXT_WINDOW must be > 0 (got {self.context_window}).")
        if not 0 < self.compact_threshold_ratio <= 1:
            raise RuntimeError(
                f"FLAIR_COMPACT_RATIO must be in (0, 1] (got {self.compact_threshold_ratio}): "
                "it is the fraction of the window past which the context gets compacted.")
        if not 0 <= self.prune_hysteresis_ratio < 1:
            raise RuntimeError(
                f"FLAIR_PRUNE_HYSTERESIS must be in [0, 1) (got {self.prune_hysteresis_ratio}).")
        if self.max_tokens >= self.context_window:
            raise RuntimeError(
                f"FLAIR_MAX_TOKENS ({self.max_tokens}) must be smaller than "
                f"FLAIR_CONTEXT_WINDOW ({self.context_window}): prompt and generation share "
                "the same window, so an output cap that big leaves no room for the context.")
        if self.max_steps <= 0:
            raise RuntimeError(f"FLAIR_MAX_STEPS must be > 0 (got {self.max_steps}).")
        if self.compact_keep_recent < 0 or self.compact_summary_max_tokens <= 0:
            raise RuntimeError(
                "FLAIR_COMPACT_KEEP must be >= 0 and FLAIR_COMPACT_SUMMARY_MAX > 0 "
                f"(got {self.compact_keep_recent} and {self.compact_summary_max_tokens}).")


def _think_steps() -> str:
    val = (os.getenv("FLAIR_THINK_STEPS") or "first").strip().lower()
    if val not in ("first", "all"):
        raise ValueError(f"Invalid FLAIR_THINK_STEPS: {val!r} (use 'first' or 'all').")
    return val


def _rules(name: str):
    """Regole di permesso da una variabile; l'errore nomina la variabile."""
    try:
        return parse_rules(os.getenv(name, ""))
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def _opt_int(name: str) -> int | None:
    """Intero facoltativo: variabile assente o vuota = None (parametro non inviato)."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer (got {raw!r})") from None


def load_config() -> Config:
    provider = os.getenv("FLAIR_PROVIDER", "deepseek").strip().lower()

    deepseek = ProviderConfig(
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        think_model=os.getenv("DEEPSEEK_THINK_MODEL", "deepseek-v4-pro"),
        temperature=_float("DEEPSEEK_TEMPERATURE", 0.0),
        reasoning_effort=os.getenv("DEEPSEEK_REASONING_EFFORT") or None,
        fast_reasoning_effort=os.getenv("DEEPSEEK_FAST_REASONING_EFFORT") or None,
        vision=_bool("DEEPSEEK_VISION", False),
    )
    openai = ProviderConfig(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        think_model=os.getenv("OPENAI_THINK_MODEL", "gpt-6.1-terra"),
        temperature=_float("OPENAI_TEMPERATURE", 0.0),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT") or None,
        fast_reasoning_effort=os.getenv("OPENAI_FAST_REASONING_EFFORT") or None,
        reasoning_summary=os.getenv("OPENAI_REASONING_SUMMARY") or None,
        vision=_bool("OPENAI_VISION", False),
    )

    local_model = os.getenv("LOCAL_MODEL", "local")
    local = ProviderConfig(
        api_key=os.getenv("LOCAL_API_KEY", "local"),   # llama-server non la verifica
        base_url=os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8001/v1"),
        model=local_model,
        think_model=os.getenv("LOCAL_THINK_MODEL", local_model),   # un solo modello in VRAM
        temperature=_float("LOCAL_TEMPERATURE", -1.0),   # -1 = non inviare: vince il server
        vision=_bool("LOCAL_VISION", False),
    )

    log_dir = os.getenv("FLAIR_LOG_DIR")
    # Risolto SUBITO (prima del chdir alla root di lavoro): un path relativo
    # resta ancorato alla directory di lancio, prevedibile per l'utente.
    ca_bundle = os.getenv("FLAIR_CA_BUNDLE")

    cfg = Config(
        provider=provider,
        deepseek=deepseek,
        openai=openai,
        local=local,
        max_tokens=_int("FLAIR_MAX_TOKENS", 8000),
        request_timeout=_int("FLAIR_TIMEOUT", 300),
        stream=_bool("FLAIR_STREAM", True),
        ca_bundle=Path(ca_bundle).expanduser().resolve() if ca_bundle else None,
        max_steps=_int("FLAIR_MAX_STEPS", 60),
        explorer_max_steps=_int("FLAIR_EXPLORER_MAX_STEPS", 20),
        think_steps=_think_steps(),
        parallel_tools=_bool("FLAIR_PARALLEL_TOOLS", True),
        parallel_tools_max_workers=_int("FLAIR_PARALLEL_TOOLS_MAX", 8),
        context_window=_int("FLAIR_CONTEXT_WINDOW", 120_000),
        compact_threshold_ratio=_float("FLAIR_COMPACT_RATIO", 0.75),
        compact_keep_recent=_int("FLAIR_COMPACT_KEEP", 8),
        compact_summary_max_tokens=_int("FLAIR_COMPACT_SUMMARY_MAX", 2000),
        compact_prune=_bool("FLAIR_COMPACT_PRUNE", True),
        prune_hysteresis_ratio=_float("FLAIR_PRUNE_HYSTERESIS", 0.10),
        image_max_side=_int("FLAIR_IMAGE_MAX_SIDE", 1536),
        image_token_estimate=_int("FLAIR_IMAGE_TOKENS", 1200),
        context_calibration=_bool("FLAIR_CTX_CALIBRATION", True),
        bg_max_jobs=_int("FLAIR_BG_MAX_JOBS", 8),
        bg_buffer_chars=_int("FLAIR_BG_BUFFER_CHARS", 262_144),
        bg_max_wait=_int("FLAIR_BG_MAX_WAIT", 30),
        bg_start_grace=_float("FLAIR_BG_START_GRACE", 1.5),
        bg_stop_grace=_float("FLAIR_BG_STOP_GRACE", 3.0),
        bg_max_lifetime=_int("FLAIR_BG_MAX_LIFETIME", 3600),
        bg_keep_finished=_int("FLAIR_BG_KEEP_FINISHED", 5),
        context_warn_ratio=_float("FLAIR_CTX_WARN", 0.85),
        context_tell_model=_bool("FLAIR_CTX_TELL_MODEL", False),
        local_keep_reasoning=_bool("LOCAL_KEEP_REASONING", True),
        local_slot_main=_opt_int("LOCAL_SLOT_MAIN"),
        local_slot_side=_opt_int("LOCAL_SLOT_SIDE"),
        post_edit_cmd=os.getenv("FLAIR_POST_EDIT_CMD", ""),
        post_edit_glob=os.getenv("FLAIR_POST_EDIT_GLOB", "*"),
        root=Path(os.getenv("FLAIR_ROOT", ".")).expanduser().resolve(),
        confine_writes=_bool("FLAIR_CONFINE_WRITES", True),
        confine_reads=_bool("FLAIR_CONFINE_READS", False),
        desktop_tools=_bool("FLAIR_DESKTOP_TOOLS", True),
        read_file_max_chars=_int("FLAIR_READ_MAX", 12000),
        grep_max_chars=_int("FLAIR_GREP_MAX", 6000),
        command_max_chars=_int("FLAIR_CMD_MAX", 8000),
        repomap_max_chars=_int("FLAIR_REPOMAP_MAX", 8000),
        list_dir_max_entries=_int("FLAIR_LISTDIR_MAX", 200),
        search_max_results=_int("FLAIR_SEARCH_MAX", 80),
        search_max_scanned=_int("FLAIR_SEARCH_SCAN_MAX", 200_000),
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        web_max_results=_int("FLAIR_WEB_MAX", 5),
        log_dir=Path(log_dir).expanduser().resolve() if log_dir else None,
        cost_warn=_float("FLAIR_COST_WARN", 0.0),
        session_dir=Path(os.getenv("FLAIR_SESSION_DIR", str(Path.home() / ".flair" / "sessions"))).expanduser().resolve(),
        memory_enabled=_bool("FLAIR_MEMORY", True),
        memory_max_chars=_int("FLAIR_MEMORY_MAX_CHARS", 4000),
        auto_approve=_bool("FLAIR_AUTO_APPROVE", False),
        read_only=_bool("FLAIR_READ_ONLY", False),
        permissions=Permissions(allow=_rules("FLAIR_ALLOW"), deny=_rules("FLAIR_DENY")),
        unattended=_bool("FLAIR_UNATTENDED", False),
        hook_pre_tool=os.getenv("FLAIR_HOOK_PRE_TOOL", "").strip(),
        hook_post_tool=os.getenv("FLAIR_HOOK_POST_TOOL", "").strip(),
        hook_stop=os.getenv("FLAIR_HOOK_STOP", "").strip(),
        max_cost=_float("FLAIR_MAX_COST", 0.0),
    )
    # Prezzi: un'unica fonte di verità (modello attivo + override FLAIR_PRICE_*),
    # la stessa usata quando si cambia provider/modello a runtime.
    cfg.refresh_pricing()
    return cfg
