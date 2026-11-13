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
- `keeps_reasoning_history` resta False (default base): coerente con
  `preserve_thinking:false` nel template — il thinking passato non torna.
Il reasoning arriva come `reasoning_content` (llama-server con --jinja lo
estrae dai blocchi <think> di default): pannello e spinner funzionano già.
"""

from __future__ import annotations

from .base import OpenAICompatProvider


class LocalProvider(OpenAICompatProvider):
    name = "local"
    token_param = "max_tokens"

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
