"""Tool su file, ricerca e comandi: il nucleo sempre presente dell'agente.

Lettura/scrittura/ricerca dirette: il modello apre i file e li legge, niente
indirezioni "outline → indovina nome → leggi" (la causa dei loop nel vecchio
progetto). Gli edit sono per match esatto di stringa: payload minimi, niente
riscritture di interi file.

I percorsi relativi partono dalla cartella di lavoro (cfg.root). Le SCRITTURE
restano lì dentro finché `cfg.confine_writes` è attivo; le LETTURE valgono ovunque
sul computer a meno di `cfg.confine_reads` (v. tools/fs.py).
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

from ..checkpoints import tracked_move, tracked_write
from ..core.tool import ToolContext, ToolError, tool
from . import fs, images, jobs, repomap, shell

# ── read_file ────────────────────────────────────────────────────────────────

@tool(
    "read_file",
    "Read a text file with line numbers. Use offset/limit for large files. "
    "Also extracts the text of common documents: DOCX, XLSX, PPTX, ODT and PDF "
    "(best-effort: scanned/CID-encoded PDFs are refused with an explanation).",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path: relative to the working directory, absolute, or ~."},
            "offset": {"type": "integer", "description": "First line (1-based). Default 1."},
            "limit": {"type": "integer", "description": "Maximum number of lines. Omitted = to the end."},
        },
        "required": ["path"],
    },
)
def read_file(ctx: ToolContext, path: str, offset: int = 1, limit: int | None = None) -> str:
    return fs.read_file_impl(ctx.cfg.root, path, offset, limit, ctx.cfg.read_file_max_chars,
                             confine=ctx.cfg.confine_reads)


# ── list_directory ───────────────────────────────────────────────────────────

@tool(
    "list_directory",
    "List files and subfolders of a directory (one level).",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Directory: relative to the working directory, absolute, or ~. Default '.' (the working directory)."}},
    },
)
def list_directory(ctx: ToolContext, path: str = ".") -> str:
    return fs.list_dir_impl(ctx.cfg.root, path, ctx.cfg.list_dir_max_entries,
                            confine=ctx.cfg.confine_reads)


# ── glob ─────────────────────────────────────────────────────────────────────

def _glob_seg_rx(seg: str) -> str:
    """Regex per UN segmento di path di un glob: `*` e `?` non attraversano mai
    il separatore; le classi `[...]` (con negazione `[!...]`) passano intatte."""
    out: list[str] = []
    i, n = 0, len(seg)
    while i < n:
        c = seg[i]
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = i + 1
            if j < n and seg[j] in "!^":
                j += 1
            if j < n and seg[j] == "]":
                j += 1
            while j < n and seg[j] != "]":
                j += 1
            if j >= n:                       # '[' senza chiusura: letterale
                out.append(re.escape(c))
            else:
                inner = seg[i + 1:j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append("[" + inner.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def _compile_glob(pattern: str) -> re.Pattern:
    """Compila un glob in regex con la VERA semantica di `**` (zero o più
    directory). fnmatch tratta `*` come "qualsiasi cosa, separatori compresi":
    `**/*.py` richiedeva quindi almeno una directory e i file alla RADICE non
    matchavano mai — proprio l'inventario (`glob **/*`) che i prompt di sistema
    raccomandano. Qui `**/` copre anche il livello zero e `*`/`?` restano dentro
    un singolo segmento (niente over-match di `src/*.py` sui nipoti)."""
    pat = pattern.replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    parts = pat.split("/")
    rx: list[str] = []
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if part == "**":
            rx.append(".*" if last else "(?:[^/]+/)*")
        else:
            rx.append(_glob_seg_rx(part) + ("" if last else "/"))
    flags = re.IGNORECASE if os.name == "nt" else 0
    return re.compile("^" + "".join(rx) + "$", flags)


@tool(
    "glob",
    ("Find files by glob pattern under a directory you know, e.g. '**/*.py' or "
     "'src/**/*.ts'."),
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern."},
            "path": {"type": "string", "description": "Starting directory. Default '.'."},
        },
        "required": ["pattern"],
    },
)
def glob(ctx: ToolContext, pattern: str, path: str = ".") -> str:
    base = fs.resolve_read(ctx.cfg, path)
    if not base.exists():
        return f"❌ Path does not exist: {fs.display(ctx.cfg.root, base)}"
    rx = _compile_glob(pattern)
    matches: list[str] = []
    for root_dir, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in fs.NOISE_DIRS]
        for f in files:
            full = Path(root_dir) / f
            relp = fs.display(ctx.cfg.root, full)
            # Regex sul path relativo (semantica `**` corretta) + comodità sul solo
            # nome file: un pattern senza '/' come '*.py' vale a ogni profondità.
            if rx.match(relp.replace("\\", "/")) or fnmatch.fnmatch(f, pattern):
                matches.append(relp)
    matches.sort()
    if not matches:
        return f"No files match '{pattern}' under {fs.display(ctx.cfg.root, base)}"
    out = f"{len(matches)} files for '{pattern}':\n" + "\n".join(matches[:300])
    if len(matches) > 300:
        out += f"\n...[{len(matches) - 300} more]"
    return out


# ── grep ─────────────────────────────────────────────────────────────────────

@tool(
    "grep",
    ("Search a regex in the text files under a directory. Returns path:line: content. Great for "
     "definitions and usages of a symbol. With `context` it also shows N lines around each "
     "match (often saves a follow-up read_file); with `files_only` it lists only the files."),
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {"type": "string", "description": "Starting directory, or a single file. Default '.'."},
            "glob_filter": {"type": "string", "description": "Filename filter, e.g. '*.py'. Optional."},
            "ignore_case": {"type": "boolean", "description": "Case-insensitive. Default false."},
            "context": {"type": "integer", "description": "Context lines before/after each match (grep -C style, max 10). Default 0."},
            "files_only": {"type": "boolean", "description": "If true, list only the files with their match counts, no lines. Default false."},
        },
        "required": ["pattern"],
    },
)
def grep(ctx: ToolContext, pattern: str, path: str = ".", glob_filter: str = "",
         ignore_case: bool = False, context: int = 0, files_only: bool = False) -> str:
    base = fs.resolve_read(ctx.cfg, path)
    if not base.exists():
        return f"❌ Path does not exist: {fs.display(ctx.cfg.root, base)}"
    ignore_case = fs.as_bool(ignore_case)   # il modello può inviare "true"/"false" come stringa
    files_only = fs.as_bool(files_only)
    try:
        context = max(0, min(int(context or 0), 10))  # tetto: il contesto non deve diventare una read_file
    except (TypeError, ValueError):
        context = 0
    try:
        rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        return f"❌ Invalid regex: {exc}"

    def _files():
        # Se 'path' è già un file, cerca in QUEL file (intuitivo: "grep in questo
        # file"); altrimenti percorri la cartella saltando le dir di rumore.
        if base.is_file():
            yield base
            return
        for root_dir, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in fs.NOISE_DIRS]
            for f in files:
                if glob_filter and not fnmatch.fnmatch(f, glob_filter):
                    continue
                yield Path(root_dir) / f

    results: list[str] = []
    n_match = 0
    for full in _files():
        if full.suffix.lower() in fs._BINARY_EXT:
            continue
        relp = fs.display(ctx.cfg.root, full)
        try:
            if files_only:
                # Scoperta larga a costo minimo: solo "file (n. match)", niente righe.
                with full.open(encoding="utf-8", errors="replace") as fh:
                    count = sum(1 for line in fh if rx.search(line))
                if count:
                    results.append(f"{relp} ({count})")
                    n_match += count
            elif context == 0:
                # Percorso classico, streaming riga per riga (invariato).
                with full.open(encoding="utf-8", errors="replace") as fh:
                    for n, line in enumerate(fh, 1):
                        if rx.search(line):
                            results.append(f"{relp}:{n}: {line.rstrip()}")
                            n_match += 1
                            if len(results) >= 400:
                                break
            else:
                # Con contesto: righe del file in memoria (solo per i file che matchano),
                # intervalli [i-C, i+C] FUSI se si toccano — come `grep -C` — così due
                # match vicini non duplicano le righe. Match marcati con ':', contesto
                # con '-', blocchi separati da '--'.
                lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
                hits = [i for i, line in enumerate(lines) if rx.search(line)]
                if not hits:
                    continue
                n_match += len(hits)
                hitset = set(hits)
                spans: list[list[int]] = []
                for i in hits:
                    lo, hi = max(0, i - context), min(len(lines) - 1, i + context)
                    if spans and lo <= spans[-1][1] + 1:
                        spans[-1][1] = max(spans[-1][1], hi)
                    else:
                        spans.append([lo, hi])
                for lo, hi in spans:
                    if results:
                        results.append("--")
                    for i in range(lo, hi + 1):
                        sep = ":" if i in hitset else "-"
                        results.append(f"{relp}{sep}{i + 1}{sep} {lines[i].rstrip()}")
                    if len(results) >= 400:
                        break
        except OSError:
            continue
        if len(results) >= 400:
            break

    if not results:
        return f"No matches for /{pattern}/ under {fs.display(ctx.cfg.root, base)}"
    label = f"{len(results)} files with matches" if files_only else f"{n_match} matches"
    out = f"{label} for /{pattern}/:\n" + "\n".join(results)
    return fs._trunc(out, ctx.cfg.grep_max_chars, hint="narrow the pattern or path")


# ── edit_file ────────────────────────────────────────────────────────────────

@tool(
    "edit_file",
    ("Surgical edit: replaces old_string with new_string. old_string must be unique in "
     "the file (include context) unless replace_all. Preferred over write_file for "
     "changing parts of an existing file."),
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path of the file to edit."},
            "old_string": {"type": "string", "description": "Exact text to replace (whitespace/indentation included)."},
            "new_string": {"type": "string", "description": "New text."},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences. Default false."},
        },
        "required": ["path", "old_string", "new_string"],
    },
    destructive=True,
)
def edit_file(ctx: ToolContext, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    return tracked_write(ctx, path, write=lambda: fs.edit_file_impl(
        ctx.cfg.root, path, old_string, new_string, replace_all, confine=ctx.cfg.confine_writes))


# ── write_file ───────────────────────────────────────────────────────────────

@tool(
    "write_file",
    ("Create or overwrite a whole text file (intermediate folders are created). Use it "
     "to create a file instead of shell redirection: no quoting or escaping issues. For "
     "targeted changes use edit_file. For very large files, write the first part and "
     "then add the rest with append=true (avoids exceeding the token limit)."),
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path."},
            "content": {"type": "string", "description": "Full file content."},
            "append": {"type": "boolean", "description": "Append instead of overwriting (to write a large file in parts). Default false."},
        },
        "required": ["path", "content"],
    },
    destructive=True,
)
def write_file(ctx: ToolContext, path: str, content: str, append: bool = False) -> str:
    return tracked_write(ctx, path, write=lambda: fs.write_file_impl(
        ctx.cfg.root, path, content, append, confine=ctx.cfg.confine_writes))


# ── run_command ──────────────────────────────────────────────────────────────

@tool(
    "run_command",
    ("Run a command in the system shell, in the working directory (tests, builds, git, "
     "linters, system operations...). Uses cmd on Windows and sh on Unix. Returns "
     "stdout+stderr and the exit code. Runs without input: a command that asks for "
     "confirmation or a password fails at once — use non-interactive flags (-y, --yes, sudo -n)."),
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Command to run."},
            "timeout": {"type": "integer", "description": "Timeout in seconds. Default 120."},
        },
        "required": ["command"],
    },
    destructive=True,
)
def run_command(ctx: ToolContext, command: str, timeout: int = 120) -> str:
    root = Path(ctx.cfg.root)
    return shell.run_command_impl(command, timeout, cwd=str(root), max_chars=ctx.cfg.command_max_chars,
                                  out_dir=root / ".flair" / shell.OUTPUT_DIRNAME, root=root)


@tool(
    "run_powershell",
    ("Run a PowerShell script, even MULTI-LINE (here-strings, Add-Type, multiple "
     "statements), in the working directory. flair writes it to a temporary file, runs "
     "it and ALWAYS deletes it (even on error or timeout). USE THIS for PowerShell "
     "instead of passing it inline to run_command: it avoids escaping and newline issues."),
    {
        "type": "object",
        "properties": {
            "script": {"type": "string", "description": "The PowerShell script (plain PowerShell, no shell escaping)."},
            "timeout": {"type": "integer", "description": "Timeout in seconds. Default 120."},
        },
        "required": ["script"],
    },
    destructive=True,
)
def run_powershell(ctx: ToolContext, script: str, timeout: int = 120) -> str:
    root = Path(ctx.cfg.root)
    try:
        proc = shell.run_powershell_script(script, timeout, cwd=str(root))
    except subprocess.TimeoutExpired:
        return f"❌ PowerShell script timed out after {timeout}s."
    except FileNotFoundError:
        return "❌ PowerShell not found on this system."
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error running the PowerShell script: {exc}"
    return shell.format_command_output(proc, None, ctx.cfg.command_max_chars, hint="filter the output",
                                       out_dir=root / ".flair" / shell.OUTPUT_DIRNAME, root=root)


@tool(
    "multi_edit",
    ("Apply multiple replacements to ONE file in a single call, in order and atomically "
     "(if one fails, the file is left untouched). More efficient than many separate "
     "edit_file calls. Each edit uses the same resilient matching as edit_file."),
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path."},
            "edits": {
                "type": "array",
                "description": "List of edits, applied in sequence.",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": {"type": "string", "description": "Text to replace."},
                        "new_string": {"type": "string", "description": "New text."},
                        "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
                    },
                    "required": ["old_string", "new_string"],
                },
            },
        },
        "required": ["path", "edits"],
    },
    destructive=True,
)
def multi_edit(ctx: ToolContext, path: str, edits: list) -> str:
    return tracked_write(ctx, path, write=lambda: _multi_edit(ctx, path, edits))


def _multi_edit(ctx: ToolContext, path: str, edits: list) -> str:
    p = fs.resolve(ctx.cfg.root, path, ctx.cfg.confine_writes)
    if not p.exists():
        return f"❌ File does not exist: {fs.display(ctx.cfg.root, p)} (use write_file to create it)"
    if p.is_dir():
        return f"❌ It is a directory: {fs.display(ctx.cfg.root, p)}"
    if not isinstance(edits, list) or not edits:
        return "❌ 'edits' must be a non-empty list of edits."

    fs.document_guard(p)
    text = p.read_text(encoding="utf-8", errors="replace")
    working = text
    notes = []
    for i, e in enumerate(edits, 1):
        if not isinstance(e, dict) or "old_string" not in e or "new_string" not in e:
            return f"❌ Edit #{i} is invalid: 'old_string' and 'new_string' are required."
        # apply_edit solleva ToolError su match non univoco → annulliamo tutto
        # (il file non è ancora stato scritto: l'operazione resta atomica).
        try:
            working, strategy = fs.apply_edit(working, e["old_string"], e["new_string"], e.get("replace_all", False))
        except ToolError as exc:
            return f"❌ Edit #{i} not applied ({exc}) — no changes were written to the file."
        notes.append(strategy)

    if working == text:
        return f"⚠️ No change: the result is identical to {fs.display(ctx.cfg.root, p)}."
    fs._atomic_write(p, working)   # il file esiste: stessa garanzia atomica di edit_file
    extra = [n for n in notes if n != "exact"]
    suffix = f" [match: {', '.join(extra)}]" if extra else ""
    return f"✓ Applied {len(edits)} edits to {fs.display(ctx.cfg.root, p)}{suffix}."


@tool(
    "repo_map",
    ("Compact map of a codebase: for each source file, its top-level definitions "
     "(functions, classes and their signatures). Use it BEFORE exploring in depth, to "
     "orient yourself cheaply instead of many list/grep/read calls. It is an overview: "
     "then read the files you need with read_file. Covers Python (precise, via AST), "
     "JS/TS, Go, Rust, Java, C#, C/C++ and many other languages."),
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Folder to map (default: the whole working directory)."},
        },
    },
)
def repo_map(ctx: ToolContext, path: str = ".") -> str:
    base = fs.resolve_read(ctx.cfg, path)
    if not base.exists():
        return f"❌ Path does not exist: {fs.display(ctx.cfg.root, base)}"
    return repomap.build_repo_map(ctx.cfg.root, base, ctx.cfg.repomap_max_chars)


@tool(
    "move_path",
    ("Move or rename a file or a folder. The destination must not exist; intermediate "
     "folders are created. Preferred over mv/move via run_command: cross-platform and "
     "with no surprises."),
    {
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Source path (file or folder)."},
            "dst": {"type": "string", "description": "Destination path (must not exist)."},
        },
        "required": ["src", "dst"],
    },
    destructive=True,
)
def move_path(ctx: ToolContext, src: str, dst: str) -> str:
    return tracked_move(ctx, src, dst, move=lambda: fs.move_path_impl(
        ctx.cfg.root, src, dst, confine=ctx.cfg.confine_writes))


@tool(
    "view_image",
    "Load an image file (png/jpg/webp/gif/bmp) so YOU can actually see it: it gets "
    "attached to the conversation right after this result. Use it for screenshots, "
    "diagrams, UI mockups, photos. Requires a vision-capable endpoint.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path of the image file (png/jpg/jpeg/webp/gif/bmp)."},
        },
        "required": ["path"],
    },
    stages_media=True,
)
def view_image(ctx: ToolContext, path: str) -> str:
    return images.view_image_impl(ctx, path)


@tool(
    "run_background",
    "Start a long command in the background and return immediately, instead of "
    "blocking the turn: scans, builds, long test suites. Runs in the working directory. "
    "You get a job id and read its output later with `job`. Use it when a command "
    "may take more than ~30s; for quick commands use run_command. NOT for "
    "interactive or full-screen programs (top, vim, prompts): they get a pipe "
    "instead of a terminal and will hang or misbehave.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Command to start in the background."},
            "stdin": {"type": "boolean", "description": "Open an input channel for the command (default false). Only for commands that READ from stdin line by line: with the channel open a program waiting for input keeps waiting, while by default it gets end-of-input immediately and proceeds."},
        },
        "required": ["command"],
    },
    destructive=True,
    background=True,
)
def run_background(ctx: ToolContext, command: str, stdin: bool = False) -> str:
    return jobs.run_background_impl(ctx, command, cwd=str(ctx.cfg.root), stdin=stdin)


@tool(
    "job",
    "Inspect the background jobs you started. action=\"check\" returns ONLY the output "
    "produced since your last check (add wait_seconds to block briefly instead of "
    "polling in a loop), action=\"list\" shows every job with its status, "
    "action=\"stop\" terminates one (the whole process tree). Jobs live only for "
    "this session.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "description": "check (read new output) | list (all jobs) | stop (terminate one) | write (send a line to the command's input) | close_stdin (signal end-of-input)."},
            "id": {"type": "string", "description": "Job id, e.g. 'j1'. Required for check and stop."},
            "wait_seconds": {"type": "integer", "description": "On check: block up to N seconds waiting for new output or for the command to finish. Default 0 (return immediately)."},
            "text": {"type": "string", "description": "On write: the line to send to the command's input (a newline is added if missing)."},
        },
        "required": ["action"],
    },
    background=True,
)
def job(ctx: ToolContext, action: str, id: str = "", wait_seconds: int = 0, text: str = "") -> str:
    return jobs.job_impl(ctx, action, id, wait_seconds, text)


# `run_powershell` non è nell'elenco: esiste solo dove PowerShell è installato, e lo
# decide chi costruisce l'agente (v. agents/main.py).
TOOLS = [read_file, list_directory, glob, grep, repo_map, edit_file, multi_edit, write_file, move_path,
         run_command, view_image, run_background, job]
