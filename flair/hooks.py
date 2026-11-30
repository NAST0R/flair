"""Hook: comandi dell'utente che flair esegue in punti fissi del ciclo.

Servono a far reagire qualcosa di ESTERNO a ciò che l'agente fa, senza toccare
flair: registrare ogni azione, mandare una notifica a fine turno, fermare una
chiamata che una regola di permesso non sa descrivere.

    FLAIR_HOOK_PRE_TOOL    prima di ogni tool. Può BLOCCARLO: exit code 2, e ciò
                           che il comando stampa è il motivo, consegnato al modello
    FLAIR_HOOK_POST_TOOL   dopo ogni tool eseguito (solo osservazione)
    FLAIR_HOOK_STOP        alla fine di ogni turno (solo osservazione)

Ogni hook riceve l'evento in JSON su stdin. Solo l'exit code 2 del pre-tool ha un
effetto; ogni altro esito — errore, timeout, comando inesistente — viene annotato
nel log e ignorato: un hook guasto non deve fermare il lavoro né, tanto meno,
bloccarlo in silenzio.

Vengono solo dalla configurazione di flair, come le regole di permesso: un
progetto non può installarne di propri. Non configurati non costano nulla; con un
hook attivo ogni tool paga l'avvio di un processo.
"""
from __future__ import annotations

import json
import logging
import subprocess

from .tools.jobs import run_bounded

log = logging.getLogger("flair.hooks")

_TIMEOUT = 30          # secondi: un hook è un controllo o una notifica, non un lavoro
_TEXT_MAX = 4000       # caratteri di output di un tool passati a un hook, e di motivo accettati

_BLOCKED = "⚠️ '{name}' was not run: a hook blocked it. Reason: {reason}"


def _run(command: str, event: dict, cfg) -> tuple[int, str] | None:
    """Esegue un hook. None se non è riuscito a girare."""
    try:
        proc = run_bounded(command, shell=True, timeout=_TIMEOUT, cwd=str(cfg.root),
                           input=json.dumps(event, ensure_ascii=False, default=str))
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.warning("Hook did not complete (%s): %s", type(exc).__name__, command)
        return None
    return proc.returncode, f"{proc.stdout or ''}{proc.stderr or ''}".strip()


def pre_tool(cfg, name: str, args: dict) -> str | None:
    """Il rifiuto da consegnare al modello se l'hook blocca la chiamata, altrimenti None."""
    if not cfg.hook_pre_tool:
        return None
    result = _run(cfg.hook_pre_tool, {"event": "pre_tool", "tool": name, "args": args}, cfg)
    if result is not None and result[0] == 2:
        return _BLOCKED.format(name=name, reason=result[1][:_TEXT_MAX] or "none given")
    return None


def post_tool(cfg, name: str, args: dict, output: str, ok: bool) -> None:
    if cfg.hook_post_tool:
        _run(cfg.hook_post_tool, {"event": "post_tool", "tool": name, "args": args, "ok": ok,
                                  "output": output[:_TEXT_MAX]}, cfg)


def stop(cfg, **summary) -> None:
    if cfg.hook_stop:
        _run(cfg.hook_stop, {"event": "stop", **summary}, cfg)
