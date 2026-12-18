"""Provider OpenAI.

Sull'API ufficiale parla la RESPONSES API, senza stato (`store: false`): è l'unica
che dà ai modelli attuali le tool call insieme al ragionamento. Da GPT-5.4 la Chat
Completions non le combina più, e alcuni GPT-6 lì non accettano tool affatto — per
un agente, che manda i tool a ogni richiesta, vuol dire non funzionare. La
traduzione da e verso la cronologia di flair sta in `responses.py`.

Dietro un altro host (OPENAI_BASE_URL: proxy, Azure, un servizio compatibile) resta
la Chat Completions della classe base; la scelta si deduce dall'endpoint e si
forza con OPENAI_API (v. config.openai_uses_responses).

In entrambi i casi:
- i modelli che ragionano si riconoscono dal nome — la serie o e tutti i GPT dal 5
  in su — e a loro non si manda `temperature`, che rifiutano;
- la profondità del ragionamento ha due manopole, come per DeepSeek: quella del
  loop normale (OPENAI_FAST_REASONING_EFFORT; se manca decide il modello) e quella
  di --think (OPENAI_REASONING_EFFORT, altrimenti 'medium').
"""

from __future__ import annotations

import re

from ..config import openai_uses_responses
from . import responses
from .base import _TRANSIENT, LLMResponse, OnDelta, OpenAICompatProvider, Usage, _StreamInterrupted


class OpenAIProvider(OpenAICompatProvider):
    name = "openai"
    token_param = "max_completion_tokens"
    # Serie o (o1, o3, o4-mini…) e ogni GPT dal 5 in su (gpt-5.4, gpt-6-luna,
    # gpt-6.1-terra…). Non fa match con gpt-4o (la 'o' è dopo '4') né con gpt-4.1.
    reasoning_regex = re.compile(r"^(?:o\d|gpt-(?:[5-9]|\d\d))", re.IGNORECASE)

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Attributo d'ISTANZA: dipende dall'endpoint dello slot, e /provider può
        # ricreare il provider su un endpoint diverso.
        self.uses_responses = openai_uses_responses(cfg.active.base_url)
        if self.uses_responses and not hasattr(self._client, "responses"):
            # Un aggiornamento fatto con `git pull` non reinstalla le dipendenze.
            raise RuntimeError("The installed openai SDK is too old for the Responses API: "
                               "run `pip install -e .` again, or set OPENAI_API=chat.")

    def _effort(self, think: bool) -> str | None:
        pc = self.cfg.active
        return (pc.reasoning_effort or "medium") if think else pc.fast_reasoning_effort

    def _apply_reasoning(self, params: dict, model: str, think: bool) -> None:
        """Chat Completions: `reasoning_effort` in cima alla richiesta."""
        if not self.is_reasoning_model(model):
            params["temperature"] = self.cfg.active.temperature
        elif effort := self._effort(think):
            params["reasoning_effort"] = effort

    def _build_params(self, messages, tools, think, max_tokens, tool_choice: str | None = None) -> dict:
        if not self.uses_responses:
            return super()._build_params(messages, tools, think, max_tokens, tool_choice)
        pc = self.cfg.active
        model = pc.think_model if think else pc.model
        reasons = self.is_reasoning_model(model)
        params: dict = {
            "model": model,
            "input": responses.to_input(messages, keep_reasoning=reasons),
            "max_output_tokens": max_tokens if max_tokens is not None else self.cfg.max_tokens,
            "store": False,
        }
        if tools:
            params["tools"] = responses.to_tools(tools)
            # "none" e non l'assenza dei tool: stesso prefisso, stessa cache (v. base).
            params["tool_choice"] = tool_choice or "auto"
        if reasons:
            reasoning = {"effort": self._effort(think), "summary": pc.reasoning_summary}
            if reasoning := {k: v for k, v in reasoning.items() if v}:
                params["reasoning"] = reasoning
        else:
            params["temperature"] = pc.temperature
        return params

    def _send(self, params: dict):
        if not self.uses_responses:
            return super()._send(params)
        return self._client.responses.create(**params)

    def _normalize(self, resp) -> LLMResponse:
        return responses.from_response(resp) if self.uses_responses else super()._normalize(resp)

    def _complete_stream(self, params: dict, on_delta: OnDelta,
                         on_reasoning: OnDelta | None = None,
                         on_reasoning_delta: OnDelta | None = None) -> LLMResponse:
        if not self.uses_responses:
            return super()._complete_stream(params, on_delta, on_reasoning, on_reasoning_delta)
        text: list[str] = []
        reasoning: list[str] = []
        shown = False
        final = None

        def show_reasoning() -> None:
            # Il ragionamento arriva prima: va mostrato prima del testo e dei tool.
            nonlocal shown
            if reasoning and not shown and on_reasoning is not None:
                on_reasoning("".join(reasoning))
            shown = True

        try:
            for event in self._send({**params, "stream": True}):
                kind = event.type
                if kind == "response.output_text.delta":
                    show_reasoning()
                    text.append(event.delta)
                    on_delta(event.delta)
                elif kind == "response.reasoning_summary_text.delta":
                    reasoning.append(event.delta)
                    if on_reasoning_delta is not None:
                        on_reasoning_delta(event.delta)
                elif kind == "response.reasoning_summary_part.added" and reasoning:
                    reasoning.append("\n\n")
                elif kind in ("response.completed", "response.incomplete"):
                    final = event.response
                elif kind in ("response.failed", "error"):
                    raise RuntimeError(f"OpenAI could not complete the response: {_failure(event)}")
        except _TRANSIENT as exc:
            raise _StreamInterrupted(bool(text), exc) from exc
        show_reasoning()
        if final is not None:
            return responses.from_response(final)
        # Lo stream si è chiuso senza l'evento finale, che porta usage e item. Con
        # del testo già a video lo si tiene (rigenerarlo lo sdoppierebbe); senza,
        # si ripiega sulla richiesta non in streaming.
        if not text:
            raise _StreamInterrupted(False, ConnectionError("the response stream ended early"))
        return LLMResponse(content="".join(text), reasoning="".join(reasoning), usage=Usage())


def _failure(event) -> str:
    """Il motivo di un evento `response.failed` o `error`, ovunque l'API lo metta."""
    error = getattr(getattr(event, "response", None), "error", None)
    return getattr(error, "message", None) or getattr(event, "message", None) or "no reason given"
