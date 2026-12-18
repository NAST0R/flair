"""Traduzione fra la cronologia di flair e la Responses API di OpenAI.

La cronologia resta nel formato Chat Completions — è la lingua comune di tutto il
resto (compattazione, potatura, sessioni, altri provider). Qui la si traduce a
request-time, in modalità SENZA STATO (`store: false`): ogni richiesta rimanda
l'intera storia, e la cache del prefisso funziona come sugli altri endpoint.

Una sola cosa non si può ricostruire dalla cronologia: gli item che il modello ha
prodotto — il ragionamento, cifrato e opaco, e la fase dei messaggi. La
documentazione chiede di rimandarli IDENTICI e nell'ordine originale, altrimenti
il modello perde il filo fra una tool call e la successiva. Per questo ogni
risposta li porta in `LLMResponse.items`, l'agente li salva nel messaggio
(`ITEMS_KEY`) e qui tornano indietro tali e quali; solo i messaggi che non li hanno
— scritti da un altro provider, o da una sessione precedente — vengono tradotti.
"""

from __future__ import annotations

import json

from .base import ITEMS_KEY, LLMResponse, ToolCall, Usage, parse_tool_args


def to_tools(tools: list[dict]) -> list[dict]:
    """Schemi dei tool: qui sono piatti, non annidati sotto `function`. `strict` va
    detto: se manca, la Responses API tenta la modalità stretta, che pretende
    schemi senza parametri facoltativi — e quelli di flair ne hanno."""
    return [{"type": "function", "strict": False, **t["function"]} for t in tools]


def _parts(content) -> str | list[dict]:
    """Contenuto di un messaggio utente: testo semplice, o parti (testo e immagini)."""
    if not isinstance(content, list):
        return content or ""
    parts: list[dict] = []
    for part in content:
        if part.get("type") == "image_url":
            parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        else:
            parts.append({"type": "input_text", "text": part.get("text", "")})
    return parts


def to_input(messages: list[dict], keep_reasoning: bool = True) -> list[dict]:
    """La cronologia come lista di item. `keep_reasoning=False` lascia fuori gli item
    di ragionamento salvati: servono a un modello che ragiona, gli altri li rifiutano."""
    items: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            saved = m.get(ITEMS_KEY)
            if saved:
                items += [it for it in saved if keep_reasoning or it.get("type") != "reasoning"]
                continue
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                items.append({"type": "function_call", "call_id": tc["id"],
                              "name": fn["name"], "arguments": fn["arguments"]})
        elif role == "tool":
            out = m.get("content")
            items.append({"type": "function_call_output", "call_id": m.get("tool_call_id"),
                          "output": out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)})
        else:
            # `developer` è il nome che questa API dà alle istruzioni di sistema.
            items.append({"role": "developer" if role == "system" else "user",
                          "content": _parts(m.get("content"))})
    return items


def usage_from(u) -> Usage:
    if not u:
        return Usage()
    details = getattr(u, "input_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    prompt = getattr(u, "input_tokens", 0) or 0
    out_details = getattr(u, "output_tokens_details", None)
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=getattr(u, "output_tokens", 0) or 0,
        total_tokens=getattr(u, "total_tokens", 0) or 0,
        cache_hit_tokens=cached,
        cache_miss_tokens=prompt - cached,
        reasoning_tokens=getattr(out_details, "reasoning_tokens", 0) or 0,
        cache_write_tokens=getattr(details, "cache_write_tokens", 0) or 0,
    )


def from_response(resp) -> LLMResponse:
    """Una risposta della Responses API nella forma che il resto di flair conosce."""
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    # Troncata (di norma dal tetto di output): una tool call può essere rimasta a
    # metà, e gli item non sono una storia da riproporre — l'agente aggiunge al
    # TESTO un marcatore di troncamento, che gli item rimandati tali e quali
    # scavalcherebbero. Vale solo ciò che è testo.
    cut = getattr(resp, "status", None) == "incomplete"
    why = getattr(getattr(resp, "incomplete_details", None), "reason", None)
    for item in resp.output:
        if item.type == "message":
            text += [getattr(p, "text", None) or getattr(p, "refusal", None) or "" for p in item.content]
        elif item.type == "function_call" and not cut:
            calls.append(ToolCall(id=item.call_id, name=item.name, arguments=parse_tool_args(item.arguments)))
        elif item.type == "reasoning":
            reasoning += [s.text for s in item.summary or []]
    return LLMResponse(
        content="".join(text),
        reasoning="\n\n".join(reasoning),
        tool_calls=calls,
        usage=usage_from(getattr(resp, "usage", None)),
        finish_reason=(("content_filter" if why == "content_filter" else "length") if cut
                       else ("tool_calls" if calls else "stop")),
        items=None if cut else [item.to_dict(mode="json") for item in resp.output],
    )
