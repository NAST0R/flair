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
    "are resolved against it, and \".\" is the directory itself.\n"
)


def location(root: Path) -> str:
    """Dice al modello IN CHE CARTELLA sta lavorando. Senza, «in questa cartella trovi
    un manuale» non aveva alcun referente: l'agente generico non riceveva il percorso
    da nessuna parte, il suo `list_directory` partiva dalla home, e si metteva a
    cercare per tutto il computer un file che aveva sotto mano.

    Sta nel system prompt perché è stabile per tutta la sessione (cambia solo con
    /root, che è già un confine in cui i prompt vengono ricostruiti): nessun effetto
    sulla cache del prefisso. Niente elenco dei file: invecchierebbe appena l'agente
    ne crea o ne cancella uno, e un `list_directory(".")` è sempre aggiornato."""
    return _LOCATION.format(path=Path(root).resolve())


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
