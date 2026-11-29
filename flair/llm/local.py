"""Provider per inference LOCALE OpenAI-compatibile (llama.cpp llama-server,
vLLM, LM Studio, ...).

Differenze rispetto alla base, pensate per llama-server:
- nessuna API key richiesta (default "local": il server non la verifica);
- prezzi a zero: i costi mostrati sono onesti ($0.0000), non stime da listino;
- `temperature` NON inviata di default: comandano i sampling del server
  (--temp/--top-p/--top-k/--min-p), che per Qwen3.6 sono quelli raccomandati.
  Inviare il default 0.0 li sovrascriverebbe col greedy — e il greedy coi
  modelli thinking Qwen produce loop di ripetizione. LOCAL_TEMPERATURE la
  invia esplicitamente se impostata (>= 0).
- il ragionamento dei passi precedenti TORNA al server (LOCAL_KEEP_REASONING,
  attivo di default): llama-server accetta `reasoning_content` nei messaggi
  dell'assistente e lo rimette nel prompt se il template lo prevede, altrimenti
  lo ignora. Prima veniva tolto a ogni richiesta, e il modello — che vedeva le
  proprie tool call ma non il perché — ripartiva ogni volta dalla domanda
  («the user is asking X…»). Perché abbia effetto il SERVER deve conservarlo:
  `--reasoning-preserve`, o `preserve_thinking:true` nei kwargs del template.
  Se un endpoint rifiuta il campo, la classe base riprova senza e smette.
Il reasoning arriva come `reasoning_content` (llama-server con --jinja lo
estrae dai blocchi <think> di default): pannello e spinner funzionano già.
"""

from __future__ import annotations

from .base import OpenAICompatProvider


class LocalProvider(OpenAICompatProvider):
    name = "local"
    token_param = "max_tokens"

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Attributi d'ISTANZA (come il profilo di DeepSeek): la rete di sicurezza
        # della classe base può spegnerli per questo endpoint senza toccare gli altri.
        keep = bool(getattr(cfg, "local_keep_reasoning", True))
        self.keeps_reasoning_history = keep
        # Anche quello delle risposte finali: col preserve thinking il server lo
        # rimette nel prompt, e così il prompt del turno dopo prosegue esattamente
        # da ciò che è stato generato.
        self.keeps_final_reasoning = keep

    def _apply_reasoning(self, params: dict, model: str, think: bool) -> None:
        pc = self.cfg.active
        if pc.temperature >= 0:   # sentinella: -1.0 = non inviare, vince il server
            params["temperature"] = pc.temperature

    def _apply_lane(self, params: dict, lane: str) -> None:
        """Instrada le due corsie su slot DIVERSI di llama-server (`id_slot`), se
        configurati. Lo slot tiene in cache KV il prompt valutato: una richiesta
        laterale che finisce su quello della conversazione principale la
        sostituisce, e il passo dopo rielabora tutto il prompt da capo — minuti, su
        una conversazione lunga. Serve un server avviato con almeno due slot
        (`--parallel 2`, e `--kv-unified` per non dimezzare il contesto di
        ciascuno): con uno solo ogni id seleziona lo stesso slot e fissarlo non
        cambia nulla. Non configurato = nessun parametro inviato, come prima."""
        slot = self.cfg.local_slot_side if lane == "side" else self.cfg.local_slot_main
        if slot is not None:
            params.setdefault("extra_body", {})["id_slot"] = slot

    def _lanes_isolated(self) -> bool:
        main, side = self.cfg.local_slot_main, self.cfg.local_slot_side
        return main is not None and side is not None and main != side
