"""Costruzione dell'agente.

Uno solo, con tutti i tool. Prima erano due («coding» e «general») scelti da un
router a ogni turno, sulla stessa conversazione: ogni cambio sostituiva system
prompt ed elenco dei tool — cioè l'intero prefisso in cache — e lasciava in
cronologia chiamate a tool che il nuovo agente non aveva, o che sotto lo stesso
nome seguivano regole diverse. Un agente solo ha un prefisso che non cambia mai
a metà sessione, e nessuna modalità da indovinare.

Ciò che distingueva le due modalità è ora una scelta di configurazione, fissata
all'avvio (quindi stabile per la cache): il perimetro dei tool sui file (scritture
e letture), il gruppo dei tool di scrivania, la memoria, la sola lettura. Di
default è acceso tutto ciò che la macchina sa fare.
"""

from __future__ import annotations

from .. import prompts
from ..core.agent import Agent
from ..core.tool import Tool, Toolset, read_only_safe
from ..tools import coding as coding_tools
from ..tools import memory as memory_tools
from ..tools import plan as plan_tools
from ..tools import shell
from ..tools import subagent as subagent_tools
from ..tools import system as system_tools
from ..tools import web as web_tools


def tools_for(cfg) -> list[Tool]:
    """I tool dell'agente per questa configurazione, in ordine stabile. Un tool spento
    NON esiste: nessuno schema inviato al modello, nessuna riga nel prompt."""
    tools = [*coding_tools.TOOLS]
    if shell.powershell_available():
        # Solo dove PowerShell è installato: altrove risponderebbe soltanto «non trovato».
        tools.insert(tools.index(coding_tools.run_command) + 1, coding_tools.run_powershell)
    tools += system_tools.TOOLS
    if cfg.desktop_tools:
        tools += system_tools.DESKTOP_TOOLS
    # Ricerca web, delega di un'indagine a un sub-agente in sola lettura (`explore`),
    # scaletta dei passi (`plan`) per i task multi-step.
    tools += [*web_tools.TOOLS, subagent_tools.explore, plan_tools.plan]
    if cfg.memory_enabled:
        # Memoria di sessione: fatti durevoli che sopravvivono a compaction e riavvii.
        tools += [memory_tools.remember, memory_tools.forget]
    if cfg.read_only:
        # Esecuzione non presidiata: né scritture né comandi né azioni sulla macchina.
        # Cade anche la famiglia dei job in background: senza poter AVVIARE un
        # processo, i tool per gestirli sarebbero schemi inviati a ogni richiesta per nulla.
        tools = read_only_safe(tools)
    return tools


def system_prompt_for(cfg, tools: list[Tool]) -> str:
    """Il prompt segue i tool: le sezioni facoltative compaiono solo se i loro tool
    esistono, così il modello non legge mai istruzioni su ciò che non ha. Ogni
    sezione si aggancia a un tool che AGISCE: in sola lettura cade anche lei, e i
    tool di lettura che restano (`search_files`) si spiegano dal proprio schema."""
    names = {t.name for t in tools}
    text = prompts.load("main")
    if "run_powershell" in names:
        text += prompts.load("powershell")
    if "open_url" in names:
        text += prompts.load("desktop")
    # Del perimetro delle modifiche si parla solo a chi ha i tool per farne.
    writes = cfg.confine_writes if "write_file" in names else None
    return (text + prompts.location(cfg.root, cfg.confine_reads, writes)
            + prompts.project_instructions(cfg.root))


def build(cfg, provider, conversation=None, **callbacks) -> Agent:
    tools = tools_for(cfg)
    return Agent(
        name="main",
        cfg=cfg,
        provider=provider,
        toolset=Toolset(tools),
        system_prompt=system_prompt_for(cfg, tools),
        conversation=conversation,
        **callbacks,
    )
