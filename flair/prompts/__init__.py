"""Caricamento dei prompt di sistema e delle istruzioni di progetto."""

from __future__ import annotations

from pathlib import Path

from ..config import PROJECT_INSTRUCTION_FILES

_DIR = Path(__file__).resolve().parent
_MAX_PROJECT_CHARS = 8000


def load(name: str) -> str:
    path = _DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")


_LOCATION = (
    "\n\n## Where you are\n"
    "Working directory: `{path}`\n"
    "When the user says \"this folder\", \"here\" or \"the current directory\", they mean this "
    "directory: look in it first — list it — before searching anywhere else. Relative paths "
    "are resolved against it, and \".\" is the directory itself.{reads}{writes}\n"
)
_READS_ANYWHERE = " You can read files anywhere on the computer: absolute paths and `~` work."
_READS_CONFINED = " The file tools can read only inside this directory and its subfolders."
_WRITES_CONFINED = (" File changes made with the editing tools are limited to this directory "
                    "and its subfolders.")
_WRITES_ANYWHERE = " The editing tools can create and change files anywhere on the computer."


def location(root: Path, confine_reads: bool = False, confine_writes: bool | None = None) -> str:
    """Dice al modello IN CHE CARTELLA sta lavorando, e fin dove arriva: dove può
    leggere e dove può modificare, secondo la configurazione. Con
    `confine_writes=None` delle scritture non si parla (il sub-agente esploratore non
    ha tool per scrivere).

    Senza la cartella, «in questa cartella trovi un manuale» non aveva alcun
    referente e l'agente si metteva a cercare per tutto il computer un file che
    aveva sotto mano. Senza il perimetro delle scritture, lo scoprirebbe solo dal
    rifiuto di un tool.

    Sta nel system prompt perché è stabile per tutta la sessione (cambia solo con
    /root, che è già un confine in cui il prompt viene ricostruito): nessun effetto
    sulla cache del prefisso. Niente elenco dei file: invecchierebbe appena l'agente
    ne crea o ne cancella uno, e un `list_directory(".")` è sempre aggiornato."""
    reads = _READS_CONFINED if confine_reads else _READS_ANYWHERE
    writes = "" if confine_writes is None else (_WRITES_CONFINED if confine_writes else _WRITES_ANYWHERE)
    return _LOCATION.format(path=Path(root).resolve(), reads=reads, writes=writes)


def project_instructions(root: Path) -> str:
    """Legge il primo file di istruzioni di progetto presente nella root (o '')."""
    for name in PROJECT_INSTRUCTION_FILES:
        p = root / name
        if p.exists() and p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not text:
                continue
            if len(text) > _MAX_PROJECT_CHARS:
                text = text[:_MAX_PROJECT_CHARS] + "\n…[instructions truncated]"
            return f"\n\n## Project-specific instructions (from {name})\n\n{text}"
    return ""
