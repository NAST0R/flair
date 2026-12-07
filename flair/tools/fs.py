"""Helper filesystem condivisi tra i tool.

`resolve(root, raw, confine)` risolve un percorso rispetto alla cartella di lavoro:
i relativi partono da lì, gli assoluti e `~` valgono come scritti. Con `confine`
garantisce che il risultato resti DENTRO la cartella.

Due limiti, entrambi di configurazione. Le SCRITTURE dei tool sui file restano
nella cartella di lavoro (`Config.confine_writes`, attivo di default). Le LETTURE
valgono ovunque sul computer («leggi il documento sul Desktop», un log in
/var/log) a meno di `Config.confine_reads`, pensato per le esecuzioni non
presidiate in cui l'agente non deve guardarsi intorno. Sono protezioni dagli
errori del modello, non un confine di sicurezza — un comando di shell legge e
scrive dove vuole. I controlli veri sono la conferma, le regole di permesso e la
sola lettura.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from pathlib import Path

from ..core.tool import ToolError
from . import documents

_BINARY_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz",
    ".tar", ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".woff", ".woff2",
    ".ttf", ".mp3", ".mp4", ".mov", ".flac", ".wav", ".jar", ".class",
}

NOISE_DIRS = {
    "__pycache__", ".git", "node_modules", "venv", ".venv", "build", "dist",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
    "target", ".next", ".gradle", "$RECYCLE.BIN", "System Volume Information",
    # Output completi dei comandi salvati da flair (v. shell.save_full_output): le
    # ricerche non devono entrarci da sole, o inquinerebbero ogni grep. Indicandone
    # il percorso restano leggibili e cercabili.
    "cmd-output",
}


class PathOutsideRoot(ToolError):
    pass


def resolve(root: Path, raw: str, confine: bool = True, reading: bool = False) -> Path:
    """Risolve `raw` rispetto a `root`. Con `confine` garantisce che resti al suo
    interno; `reading` dice soltanto quale dei due limiti nominare nel rifiuto."""
    p = Path(raw).expanduser()
    candidate = (p if p.is_absolute() else root / p).resolve()
    if confine:
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            what, option = (("Reading is", "FLAIR_CONFINE_READS") if reading
                            else ("File changes are", "FLAIR_CONFINE_WRITES"))
            raise PathOutsideRoot(
                f"Path outside the working directory ({root}): {raw}. {what} confined "
                f"to it; the user can lift this with {option}=false."
            ) from exc
    return candidate


def resolve_read(cfg, raw: str) -> Path:
    """Un percorso da LEGGERE: ovunque, a meno che la configurazione confini anche le letture."""
    return resolve(cfg.root, raw, cfg.confine_reads, reading=True)


def display(root: Path, p: Path) -> str:
    """Path leggibile: relativo alla cartella di lavoro se è al suo interno, altrimenti assoluto."""
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def add_line_numbers(text: str, start: int = 1) -> str:
    lines = text.splitlines()
    width = len(str(start + len(lines) - 1)) if lines else 1
    return "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines, start=start))


def _trunc(text: str, limit: int, hint: str = "") -> str:
    if len(text) <= limit:
        return text
    extra = f"\n...[output truncated at {limit} chars{'; ' + hint if hint else ''}]"
    return text[:limit] + extra


# Caratteri che si MOSTRANO come spazi normali (o come nulla) ma hanno byte
# diversi: NBSP e parenti (testo passato da HTML/word processor, tabelle
# Markdown generate) e gli zero-width. Sono la causa classica del loop "leggo,
# copio esattamente, il match fallisce lo stesso". La punteggiatura TIPOGRAFICA
# (em/en dash, virgolette curve, ellissi) ha un gradino DEDICATO di ultima
# istanza più sotto: il modello la piega in ASCII quando compone l'old_string
# (caso di campo: README con 100 em dash), ma piegarla è più invasivo della
# normalizzazione degli invisibili, quindi arriva solo dopo, con l'univocità
# della finestra a fare da rete.
_WS_EXOTIC = "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_INVISIBLE_MAP: dict[int, int | None] = {ord(c): ord(" ") for c in _WS_EXOTIC}
_INVISIBLE_MAP.update({ord(c): None for c in _ZERO_WIDTH})


def _normalize_invisible(s: str) -> str:
    """Spazi Unicode esotici → " ", zero-width rimossi. Usata SOLO come chiave di
    confronto per localizzare il blocco: il testo del file non viene mai riscritto
    da questa funzione (il rimpiazzo è il new_string fornito dal modello)."""
    return s.translate(_INVISIBLE_MAP)


_TYPOGRAPHIC_FOLD: dict[int, int | str] = {ord(c): ord("-") for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"}
_TYPOGRAPHIC_FOLD.update({ord(c): ord("'") for c in "\u2018\u2019\u201a\u201b"})
_TYPOGRAPHIC_FOLD.update({ord(c): ord('"') for c in "\u201c\u201d\u201e\u201f"})
_TYPOGRAPHIC_FOLD[0x2026] = "..."


def _fold_typographic(s: str) -> str:
    """Chiave di ultima istanza: invisibili normalizzati, punteggiatura tipografica
    piegata in ASCII (dash, virgolette curve, ellissi) e run di spazi collassati.
    Come sopra: SOLO localizzazione, mai riscrittura del testo del file."""
    return " ".join(s.translate(_INVISIBLE_MAP).translate(_TYPOGRAPHIC_FOLD).split())


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _reindent(new: str, old_base: str, file_base: str) -> str:
    """Ri-basa l'indentazione di `new` da `old_base` a `file_base`, preservando
    l'indentazione relativa interna al blocco."""
    out = []
    for line in new.split("\n"):
        if not line.strip():
            out.append("")
            continue
        rel = line[len(old_base):] if line.startswith(old_base) else line.lstrip()
        out.append(file_base + rel)
    return "\n".join(out)


def _unique_window(text_lines: list[str], old_lines: list[str], key) -> int | None:
    """Indice dell'unica finestra che combacia secondo `key`, o None se zero/ambigua."""
    n, L = len(text_lines), len(old_lines)
    matches = [
        i for i in range(0, n - L + 1)
        if all(key(text_lines[i + k]) == key(old_lines[k]) for k in range(L))
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ToolError(
            f"old_string matches {len(matches)} blocks (up to whitespace). "
            "Add context to make it unique."
        )
    return None


def as_bool(v: object) -> bool:
    """Coerce un valore in bool, gestendo le stringhe ("true"/"false"/"1"/"0", ecc.)
    che il modello a volte invia al posto di un booleano JSON. Senza questo,
    replace_all="false" sarebbe *truthy* → True, invertendo silenziosamente il
    comportamento atteso."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "si", "sì", "y", "vero", "on"}
    return bool(v)


def apply_edit(text: str, old: str, new: str, replace_all: bool = False) -> tuple[str, str]:
    """Applica una sostituzione `old`→`new` con fallback tolleranti agli spazi.

    Ritorna (nuovo_testo, strategia). Solleva ToolError se non trova un match
    univoco. Strategie, in ordine di preferenza: esatto, spazi esterni, fine-riga,
    indentazione.
    """
    replace_all = as_bool(replace_all)   # il modello può inviare "true"/"false" come stringa
    if not old:
        raise ToolError("old_string is empty: specify the text to replace.")

    # 1. Match esatto.
    n = text.count(old)
    if n >= 1:
        if n > 1 and not replace_all:
            raise ToolError(
                f"old_string occurs {n} times. Add context to make it "
                "unique, or use replace_all=true."
            )
        count = -1 if replace_all else 1
        return text.replace(old, new, count), "exact"

    if replace_all:
        raise ToolError("old_string not found (replace_all requires an exact match).")

    # 2. Spazi esterni dell'intero blocco ignorati.
    stripped = old.strip()
    if stripped and text.count(stripped) == 1:
        return text.replace(stripped, new, 1), "outer whitespace ignored"

    # 3/4. Match per riga: prima ignorando il fine-riga, poi l'indentazione.
    text_lines = text.split("\n")
    old_lines = old.split("\n")
    if old_lines and old_lines[-1] == "":
        old_lines = old_lines[:-1]  # ignora newline finale dell'old_string
    if not old_lines:
        raise ToolError("old_string not found.")

    for key, label in ((lambda s: s.rstrip(), "line-ending tolerant"),
                       (lambda s: s.strip(), "indentation tolerant"),
                       (lambda s: _normalize_invisible(s).strip(), "invisible characters normalized"),
                       (_fold_typographic, "typographic punctuation folded")):
        idx = _unique_window(text_lines, old_lines, key)
        if idx is None:
            continue
        starts = _line_starts(text)
        start_off = starts[idx]
        end_line = idx + len(old_lines)
        end_off = starts[end_line] if end_line < len(starts) else len(text)
        matched = text[start_off:end_off]

        old_base = _leading_ws(old_lines[0])
        file_base = _leading_ws(text_lines[idx])
        replacement = _reindent(new, old_base, file_base)
        if matched.endswith("\n") and not replacement.endswith("\n"):
            replacement += "\n"
        return text[:start_off] + replacement + text[end_off:], label

    hint = ""
    exotic = sorted({ch for ch in text if ch in _WS_EXOTIC or ch in _ZERO_WIDTH})
    if exotic:
        names = ", ".join(f"U+{ord(c):04X}" for c in exotic[:5])
        hint = (f" Note: the file contains invisible characters ({names}); matching already "
                "normalizes them and folds typographic punctuation (dashes, curly quotes, "
                "ellipsis), so the difference is elsewhere: re-read the exact lines and build "
                "a shorter old_string from a smaller unique span.")
    raise ToolError(
        "old_string not found. Re-read the file with read_file and copy the exact "
        "text to replace (indentation included)." + hint
    )


def move_path_impl(root: Path, src: str, dst: str, confine: bool = True) -> str:
    """Sposta o rinomina un file o una cartella. Semantica DETERMINISTICA e prudente:
    con `confine` entrambi i capi restano nella cartella di lavoro (niente sponda per
    uscirne); la destinazione NON deve esistere (mai sovrascritture silenziose, mai
    lo "sposta DENTRO la cartella" implicito di mv); le cartelle intermedie della
    destinazione vengono create. Cross-platform e robusto anche tra filesystem
    diversi (shutil.move)."""
    p_src = resolve(root, src, confine)
    p_dst = resolve(root, dst, confine)
    if not p_src.exists():
        return f"❌ Source path does not exist: {display(root, p_src)}"
    if p_dst.exists():
        return (f"❌ Destination already exists: {display(root, p_dst)}. "
                "Choose a different name or remove the existing file first.")
    if p_src == p_dst:
        return "⚠️ Source and destination are the same: nothing to do."
    try:
        if p_dst.is_relative_to(p_src):  # es. spostare una cartella dentro sé stessa
            return "❌ Destination is inside the source: cannot move."
    except AttributeError:  # pragma: no cover - Python < 3.9 non supportato comunque
        pass
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(p_src), str(p_dst))
    except OSError as exc:
        return f"❌ Move failed: {exc}"
    kind = "directory" if p_dst.is_dir() else "file"
    return f"✓ Moved ({kind}): {display(root, p_src)} → {display(root, p_dst)}"


def _atomic_write(p: Path, content: str) -> None:
    """Scrittura ATOMICA di un file esistente: file temporaneo nella STESSA cartella +
    os.replace (atomico anche su Windows). Un crash o un'interruzione a metà scrittura non
    lascia mai il file monco: resta il vecchio o c'è il nuovo completo. Preserva i permessi
    del file originale (su Windows è un no-op innocuo). Pensata per sovrascritture/edit,
    dove c'è del contenuto da NON perdere; la creazione di file nuovi resta scrittura diretta.
    """
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        with contextlib.suppress(OSError):
            os.chmod(tmp, os.stat(p).st_mode & 0o7777)  # preserva i permessi del file esistente
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def document_guard(p: Path) -> None:
    """Gli edit testuali su un documento binario lo corromperebbero: read_file ne
    ESTRAE il testo, ma la modifica va fatta sulla sorgente (o su un export)."""
    if p.suffix.lower() in documents.DOCUMENT_EXTS:
        raise ToolError(
            f"{p.suffix} is a binary document format: read_file extracts its text, "
            "but text edits would corrupt the file. Edit the source (or export to a "
            "text format) instead."
        )


def read_file_impl(root: Path, path: str, offset: int, limit: int | None, max_chars: int,
                   confine: bool = False) -> str:
    p = resolve(root, path, confine, reading=True)
    if not p.exists():
        return f"❌ File does not exist: {display(root, p)}"
    if p.is_dir():
        return f"❌ It is a directory, not a file: {display(root, p)} (use list_directory)"
    suffix = p.suffix.lower()
    kind = ""
    if suffix in documents.DOCUMENT_EXTS:
        # L'estrazione ALIMENTA la pipeline standard: offset/limit/budget/header
        # onesto e hint di continuazione valgono anche per i documenti.
        text, label = documents.extract_text(p)
        kind = f"{label} text · "
    elif suffix in _BINARY_EXT:
        return f"❌ Binary file, not readable as text: {display(root, p)}"
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    offset = max(1, offset)
    end = total if limit is None else min(total, offset - 1 + limit)

    # Budget caratteri applicato PRIMA dell'header, per righe intere: l'header dichiara
    # SEMPRE il range davvero consegnato. (Prima l'header era composto sul range richiesto
    # e il corpo veniva amputato dopo: su file grandi certificava letture "complete" mai
    # avvenute — la fonte meccanica delle false visioni d'insieme del modello.)
    budget = max(200, max_chars - 160)          # margine per header e hint di continuazione
    used = 0
    real_end = offset - 1
    for i in range(offset - 1, end):
        cost = len(lines[i]) + 8                # numeri di riga + tab + newline
        if used + cost > budget and real_end >= offset:
            break                               # almeno una riga viene sempre consegnata
        used += cost
        real_end = i + 1
    if real_end < offset:                       # riga singola oltre il budget (es. minificato)
        real_end = min(offset, total)

    chunk = "\n".join(lines[offset - 1:real_end])
    header = f"{display(root, p)}  ({kind}lines {offset}-{real_end} of {total})\n"
    out = header + add_line_numbers(chunk, start=offset)
    if real_end < total:
        out += f"\n...[{total - real_end} more lines; continue with read_file(path, offset={real_end + 1})]"
    # _trunc resta solo come rete per il caso patologico della riga singola enorme.
    return _trunc(out, max_chars, hint="read a smaller range with offset/limit")


def list_dir_impl(root: Path, path: str, max_entries: int, confine: bool = False) -> str:
    p = resolve(root, path, confine, reading=True)
    if not p.exists():
        return f"❌ Directory does not exist: {display(root, p)}"
    if not p.is_dir():
        return f"❌ Not a directory: {display(root, p)}"

    entries: list[str] = []
    try:
        children = sorted(p.iterdir(), key=lambda c: (c.is_file(), c.name.lower()))
    except PermissionError:
        return f"❌ Permission denied: {display(root, p)}"
    for child in children:
        if child.name in NOISE_DIRS:
            continue
        if child.is_dir():
            entries.append(f"{child.name}/")
        else:
            try:
                size = child.stat().st_size
            except OSError:
                size = 0
            entries.append(f"{child.name}  ({size} B)")

    if not entries:
        return f"{display(root, p)}/  (empty)"
    shown = entries[:max_entries]
    out = f"{display(root, p)}/\n" + "\n".join(shown)
    if len(entries) > len(shown):
        out += f"\n...[{len(entries) - len(shown)} more entries]"
    return out


def write_file_impl(root: Path, path: str, content: str, append: bool = False,
                    confine: bool = True) -> str:
    """Crea o sovrascrive un file di testo. Con `append=True` aggiunge in coda
    invece di sovrascrivere: serve a scrivere file grandi in più parti, restando
    sotto il limite di token per chiamata."""
    p = resolve(root, path, confine)
    if p.is_dir():
        return f"❌ It is a directory: {display(root, p)}"
    existed = p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    if append and existed:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(content)
        return f"✓ Appended to {display(root, p)} ({len(content)} chars)."
    if existed:
        _atomic_write(p, content)   # sovrascrittura ATOMICA: protegge il contenuto preesistente
    else:
        p.write_text(content, encoding="utf-8")  # file nuovo: nessun dato pregresso a rischio
    verb = "Overwrote" if existed else "Created"
    return f"✓ {verb} {display(root, p)} ({len(content)} chars)."


def edit_file_impl(root: Path, path: str, old_string: str, new_string: str,
                   replace_all: bool = False, confine: bool = True) -> str:
    """Sostituzione esatta (match resiliente via apply_edit, che solleva ToolError
    sui match ambigui: gestita a monte come messaggio pulito)."""
    p = resolve(root, path, confine)
    if not p.exists():
        return f"❌ File does not exist: {display(root, p)} (use write_file to create it)"
    if p.is_dir():
        return f"❌ It is a directory: {display(root, p)}"
    document_guard(p)
    text = p.read_text(encoding="utf-8", errors="replace")
    new_text, strategy = apply_edit(text, old_string, new_string, replace_all)
    if new_text == text:
        return f"⚠️ No change: the result is identical to {display(root, p)}."
    _atomic_write(p, new_text)   # il file esiste: scrittura atomica, così un crash non lo corrompe
    note = "" if strategy == "exact" else f" [match: {strategy}]"
    return f"✓ Edited {display(root, p)}{note}."
