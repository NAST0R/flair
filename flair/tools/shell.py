"""Esecuzione robusta di comandi di shell, multipiattaforma.

Due problemi che questo modulo risolve:

1. Su Windows i comandi multi-riga passati a cmd.exe (shell=True) vengono spezzati
   sui ritorni a capo: un `powershell -Command "...multi-riga..."` non arriva intatto
   e fallisce silenziosamente.
2. Gli script PowerShell complessi (here-string, Add-Type, più istruzioni) sono fragili
   inline a causa dell'escaping delle virgolette.

Per entrambi scriviamo lo script in un `.ps1` dentro una cartella temporanea ed
eseguiamo PowerShell con `-File`. La cartella temporanea è gestita da un context
manager (`TemporaryDirectory`): viene SEMPRE rimossa all'uscita dal blocco — anche
in caso di eccezione o timeout — quindi non restano file orfani sul sistema.
I comandi a riga singola continuano a passare per la shell (pipe, redirezioni,
%VAR%, builtin di cmd/sh).
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from . import fs
from .jobs import run_bounded

_OS = platform.system()  # 'Windows' | 'Darwin' | 'Linux'
_PS_EXE = "powershell" if _OS == "Windows" else "pwsh"


def powershell_available() -> bool:
    """PowerShell è installato su questa macchina? Decide se il tool `run_powershell`
    esiste: dove manca sarebbe uno schema inviato a ogni richiesta per rispondere
    soltanto «non trovato»."""
    return shutil.which(_PS_EXE) is not None

# `powershell [-flag...] -Command "<script>"` → cattura <script> (anche multi-riga).
_PS_WRAPPER = re.compile(
    r'^(?:powershell|pwsh)(?:\.exe)?\b[^"]*?\s-(?:command|c)\s+"(.*)"$',
    re.IGNORECASE | re.DOTALL,
)


def run_powershell_script(script: str, timeout: int, cwd: str | None = None) -> subprocess.CompletedProcess:
    """Esegue uno script PowerShell scrivendolo in un `.ps1` temporaneo.

    Il file vive dentro una `TemporaryDirectory`: alla fine del blocco `with` la
    cartella (e quindi il `.ps1`) viene rimossa SEMPRE — successo, errore o timeout.
    Questa è la garanzia di pulizia: nessun residuo sul filesystem.

    Solleva ``subprocess.TimeoutExpired`` / ``FileNotFoundError`` come
    ``subprocess.run``; la gestione resta al chiamante. Gira senza stdin e con la
    terminazione dell'intero albero allo scadere (v. jobs.run_bounded).
    """
    with tempfile.TemporaryDirectory(prefix="flair_ps_") as tmpdir:
        path = os.path.join(tmpdir, "script.ps1")
        with open(path, "w", encoding="utf-8-sig") as fh:  # BOM: PowerShell legge l'UTF-8
            fh.write(script)
        # run_bounded: stdin chiuso e, allo scadere, terminazione dell'ALBERO — prima
        # moriva powershell.exe ma i comandi lanciati dallo script sopravvivevano.
        return run_bounded([_PS_EXE, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path],
                           shell=False, timeout=timeout, cwd=cwd)


def powershell_script_for(command: str, is_windows: bool) -> str | None:
    """Per un comando *multi-riga su Windows*, restituisce il corpo PowerShell da
    eseguire tramite `.ps1` (scartando un eventuale wrapper `powershell -Command
    "..."`, così il nesting di processi sparisce). Restituisce ``None`` quando il
    comando va eseguito normalmente con la shell (riga singola, o non-Windows)."""
    if not is_windows or "\n" not in command:
        return None
    m = _PS_WRAPPER.match(command.strip())
    return m.group(1) if m else command


def run_shell(command: str, timeout: int, cwd: str | None = None) -> subprocess.CompletedProcess:
    """Esegue ``command`` e restituisce il CompletedProcess (stdout/stderr/returncode).

    Solleva ``subprocess.TimeoutExpired`` allo scadere del timeout, come
    ``subprocess.run``: la gestione resta a carico del chiamante.
    """
    script = powershell_script_for(command, _OS == "Windows")
    if script is not None:
        return run_powershell_script(script, timeout, cwd)
    # run_bounded e non subprocess.run: stdin non ereditato dal REPL (un comando che
    # chiede conferma fallisce subito invece di restare appeso col prompt
    # invisibile) e nessun orfano allo scadere del timeout (v. jobs.run_bounded).
    return run_bounded(command, shell=True, timeout=timeout, cwd=cwd)


OUTPUT_DIRNAME = "cmd-output"      # presente in fs.NOISE_DIRS: le ricerche lo saltano
_KEEP_OUTPUTS = 20                 # output completi conservati per cartella


def save_full_output(text: str, out_dir: Path) -> Path | None:
    """Salva l'output COMPLETO di un comando il cui risultato è stato troncato.

    Senza, l'eccedenza andava persa e l'unico rimedio era rilanciare il comando con
    un filtro — cioè rieseguire una suite di test o una build per rileggerne la
    coda. Con il file, il modello legge l'intervallo che gli serve o ci cerca
    dentro. La cartella si auto-esclude da git (`.gitignore` con `*`) e conserva
    solo gli ultimi output. Salvare è un di più: se fallisce, il comando no."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        ignore = out_dir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")
        path = out_dir / f"cmd-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}.txt"
        path.write_text(text, encoding="utf-8", errors="replace")
        stale = sorted(out_dir.glob("cmd-*.txt"), key=lambda f: f.stat().st_mtime)[:-_KEEP_OUTPUTS]
        for old in stale:
            old.unlink(missing_ok=True)
        return path
    except OSError:
        return None


def format_command_output(proc: subprocess.CompletedProcess, command: str | None,
                          max_chars: int, hint: str = "", out_dir: Path | None = None,
                          root: Path | None = None) -> str:
    """Compone l'output di un processo (stdout + eventuale stderr + exit code) e lo
    tronca. Se ``command`` è dato, antepone la riga ``$ command``. Unico punto per
    questa formattazione, condiviso da run_command e run_powershell.

    Con ``out_dir``, un output oltre il tetto viene salvato per intero e il
    risultato dice dove: il percorso è relativo a ``root`` quando il file sta nella
    cartella di lavoro."""
    out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    header = (f"$ {command}\n" if command else "") + f"(exit code {proc.returncode})\n"
    full = header + out.strip()
    if out_dir is not None and len(full) > max_chars:
        saved = save_full_output(full, out_dir)
        if saved is not None:
            try:
                shown = saved.relative_to(root).as_posix() if root is not None else str(saved)
            except ValueError:
                shown = str(saved)
            hint = (f"the full output ({len(full)} chars) is saved in {shown}: read it in "
                    "ranges with read_file, or search it with grep, instead of re-running "
                    "the command")
    return fs._trunc(full, max_chars, hint=hint)


def run_command_impl(command: str, timeout: int, cwd: str | None, max_chars: int,
                     out_dir: Path | None = None, root: Path | None = None) -> str:
    """Esegue un comando di shell e ne restituisce l'output formattato/troncato."""
    try:
        proc = run_shell(command, timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return f"❌ Command timed out after {timeout}s: {command}"
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error running the command: {exc}"
    return format_command_output(proc, command, max_chars, hint="filter or redirect the output",
                                 out_dir=out_dir, root=root)
