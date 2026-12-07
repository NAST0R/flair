"""Tool di sistema e di scrivania, cross-platform (Windows, macOS, Linux).

Due gruppi:
- `TOOLS` — informazioni sulla macchina (sistema, data e ora): sempre presenti.
- `DESKTOP_TOOLS` — ciò che ha senso solo davanti a una scrivania: aprire URL, file
  e applicazioni, gli appunti, la ricerca nelle cartelle dell'utente. Si spengono
  tutti insieme con FLAIR_DESKTOP_TOOLS=false (un server non ha un browser da
  aprire). I tool che AGISCONO sulla macchina (`acts=True`) spariscono comunque in
  sola lettura.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from ..core.tool import ToolContext, tool
from . import fs

_OS = platform.system()  # 'Windows' | 'Darwin' | 'Linux'


def _run_quiet(args: list[str], text_input: str | None = None, timeout: int = 15) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, errors="replace",
                          input=text_input, timeout=timeout)


def _user_dirs() -> list[Path]:
    """Cartelle utente comuni in cui cercare (curate, esistenti)."""
    home = Path.home()
    names = ["Music", "Downloads", "Desktop", "Documents", "Videos", "Pictures",
             "Musica", "Scaricati", "Scrivania", "Documenti", "Video", "Immagini"]
    dirs = [home / n for n in names]
    # Linux: rispetta le XDG user dirs (possono essere localizzate).
    if _OS == "Linux":
        for key in ("MUSIC", "DOWNLOAD", "DESKTOP", "DOCUMENTS", "VIDEOS", "PICTURES"):
            try:
                r = _run_quiet(["xdg-user-dir", key])
                if r.returncode == 0 and r.stdout.strip():
                    dirs.append(Path(r.stdout.strip()))
            except (OSError, subprocess.SubprocessError):
                break
    seen, out = set(), []
    for d in dirs:
        if d.exists() and d.is_dir() and str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out or [home]


# ── open_url ─────────────────────────────────────────────────────────────────

@tool(
    "open_url",
    "Open a URL in the default browser. Use this for 'open the browser' or to open a website.",
    {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "URL to open (https://...). To open just the browser use about:blank."}},
        "required": ["url"],
    },
    acts=True,
)
def open_url(ctx: ToolContext, url: str) -> str:
    if not (url.startswith("http://") or url.startswith("https://") or url.startswith("about:")):
        url = "https://" + url
    try:
        ok = webbrowser.open(url)
        return f"✓ Opened in the browser: {url}" if ok else f"⚠️ Could not open the browser for {url}"
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error opening the URL: {exc}"


# ── open_path ────────────────────────────────────────────────────────────────

@tool(
    "open_path",
    "Open a file or folder with the system default application (e.g. a song in the player, a PDF in the reader, a folder in the file manager).",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Path of the file or folder: relative to the working directory, absolute, or ~."}},
        "required": ["path"],
    },
    acts=True,
)
def open_path(ctx: ToolContext, path: str) -> str:
    p = fs.resolve_read(ctx.cfg, path)
    if not p.exists():
        return f"❌ Path does not exist: {p}"
    try:
        if _OS == "Windows":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif _OS == "Darwin":
            _run_quiet(["open", str(p)])
        else:
            _run_quiet(["xdg-open", str(p)])
        return f"✓ Opened: {p}"
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error opening the path: {exc}"


# ── open_application ─────────────────────────────────────────────────────────

@tool(
    "open_application",
    "Launch an application by name (e.g. 'chrome', 'notepad', 'code', 'spotify'). Best-effort cross-platform.",
    {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Application name or executable."}},
        "required": ["name"],
    },
    acts=True,
)
def open_application(ctx: ToolContext, name: str) -> str:
    try:
        if _OS == "Windows":
            # 'start' risolve gli eseguibili via PATH e App Paths del registro.
            subprocess.Popen(["cmd", "/c", "start", "", name], shell=False)
            return f"✓ Launch requested: {name}"
        if _OS == "Darwin":
            r = _run_quiet(["open", "-a", name])
            return f"✓ Launched: {name}" if r.returncode == 0 else f"❌ App not found: {name} ({r.stderr.strip()})"
        # Linux: prova l'eseguibile diretto, poi gtk-launch.
        try:
            subprocess.Popen([name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"✓ Launched: {name}"
        except FileNotFoundError:
            r = _run_quiet(["gtk-launch", name])
            if r.returncode == 0:
                return f"✓ Launched: {name}"
            return f"❌ Application not found: {name}"
    except Exception as exc:  # noqa: BLE001
        return f"❌ Error launching the application: {exc}"


# ── search_files ─────────────────────────────────────────────────────────────

@tool(
    "search_files",
    ("Find a file when you do NOT know where it is: searches by name and optional "
     "extension in the user folders (Music, Downloads, Desktop, Documents, Videos, "
     "Pictures), or in 'locations'. Great for 'find me a song', 'where is that PDF'. "
     "Inside a folder you already know, use glob instead."),
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text to search in the filename (case-insensitive). Empty = any name."},
            "extensions": {"type": "array", "items": {"type": "string"}, "description": "Extensions to filter, e.g. ['.mp3', '.flac']. Optional."},
            "locations": {"type": "array", "items": {"type": "string"}, "description": "Folders to search in. Optional (default: user folders)."},
        },
    },
)
def search_files(ctx: ToolContext, query: str = "", extensions: list[str] | None = None, locations: list[str] | None = None) -> str:
    # Il modello a volte passa una stringa al posto di una lista (es. extensions="mp3"):
    # senza questo, "mp3" verrebbe iterato carattere per carattere → zero risultati silenziosi.
    if isinstance(extensions, str):
        extensions = [extensions]
    if isinstance(locations, str):
        locations = [locations]
    q = (query or "").lower()
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in (extensions or [])}
    if locations:
        roots = [fs.resolve_read(ctx.cfg, p) for p in locations]
    else:
        # Con le letture confinate le cartelle dell'utente sono fuori portata.
        roots = [ctx.cfg.root] if ctx.cfg.confine_reads else _user_dirs()
    roots = [r for r in roots if r.exists()]
    if not roots:
        return "❌ None of the given folders exists."

    results: list[str] = []
    scanned = 0
    truncated = False
    for base in roots:
        for root_dir, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in fs.NOISE_DIRS and not d.startswith(".")]
            for f in files:
                scanned += 1
                if scanned > ctx.cfg.search_max_scanned:
                    truncated = True
                    break
                if exts and Path(f).suffix.lower() not in exts:
                    continue
                if q and q not in f.lower():
                    continue
                results.append(str(Path(root_dir) / f))
                if len(results) >= ctx.cfg.search_max_results:
                    truncated = True
                    break
            if truncated:
                break
        if truncated:
            break

    if not results:
        where = ", ".join(str(r) for r in roots)
        return f"No files found (query='{query}', extensions={sorted(exts) or 'any'}) in: {where}"
    out = f"{len(results)} files found:\n" + "\n".join(results)
    if truncated:
        out += "\n...[search stopped at the limit; narrow query/extensions or set 'locations']"
    return out


# ── system_info ──────────────────────────────────────────────────────────────

@tool(
    "system_info",
    "Return system information: OS, version, architecture, CPU, RAM (if available), hostname.",
    {"type": "object", "properties": {}},
)
def system_info(ctx: ToolContext) -> str:
    lines = [
        f"OS: {platform.system()} {platform.release()} ({platform.version()})",
        f"Architecture: {platform.machine()}",
        f"Processor: {platform.processor() or 'n/a'}",
        f"Logical CPUs: {os.cpu_count()}",
        f"Hostname: {platform.node()}",
        f"Python: {platform.python_version()} ({sys.executable})",
    ]
    try:
        import psutil  # opzionale

        vm = psutil.virtual_memory()
        lines.append(f"RAM: {vm.used // (1024**2)} MB used / {vm.total // (1024**2)} MB ({vm.percent}%)")
        lines.append(f"CPU usage: {psutil.cpu_percent(interval=0.2)}%")
    except Exception:  # noqa: BLE001
        lines.append("RAM/CPU%: (install 'psutil' for details)")
    return "\n".join(lines)


# ── get_datetime ─────────────────────────────────────────────────────────────

@tool(
    "get_datetime",
    "Return the current system date and time. Use it instead of guessing the date.",
    {"type": "object", "properties": {}},
)
def get_datetime(ctx: ToolContext) -> str:
    now = datetime.now().astimezone()
    return now.strftime("%A %d %B %Y, %H:%M:%S %Z").strip()


# ── clipboard ────────────────────────────────────────────────────────────────


def _clipboard_get() -> tuple[bool, str]:
    try:
        import pyperclip  # opzionale, multipiattaforma

        return True, pyperclip.paste()
    except Exception:  # noqa: BLE001
        pass
    try:
        if _OS == "Windows":
            r = _run_quiet(["powershell", "-NoProfile", "-Command", "Get-Clipboard"])
        elif _OS == "Darwin":
            r = _run_quiet(["pbpaste"])
        else:
            for cmd in (["xclip", "-selection", "clipboard", "-o"], ["xsel", "-b"], ["wl-paste"]):
                try:
                    r = _run_quiet(cmd)
                    break
                except FileNotFoundError:
                    continue
            else:
                return False, "no clipboard tool (install xclip/xsel/wl-clipboard or pyperclip)"
        if r.returncode == 0:
            return True, r.stdout
        return False, r.stderr.strip() or "clipboard error"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _clipboard_set(text: str) -> tuple[bool, str]:
    try:
        import pyperclip

        pyperclip.copy(text)
        return True, ""
    except Exception:  # noqa: BLE001
        pass
    try:
        if _OS == "Windows":
            _run_quiet(["clip"], text_input=text)
        elif _OS == "Darwin":
            _run_quiet(["pbcopy"], text_input=text)
        else:
            for cmd in (["xclip", "-selection", "clipboard"], ["xsel", "-b", "-i"], ["wl-copy"]):
                try:
                    _run_quiet(cmd, text_input=text)
                    break
                except FileNotFoundError:
                    continue
            else:
                return False, "no clipboard tool available"
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@tool(
    "clipboard_get",
    "Read the text currently in the system clipboard.",
    {"type": "object", "properties": {}},
)
def clipboard_get(ctx: ToolContext) -> str:
    ok, val = _clipboard_get()
    if not ok:
        return f"❌ Could not read the clipboard: {val}"
    return f"Clipboard:\n{val}" if val else "(clipboard is empty)"


@tool(
    "clipboard_set",
    "Write text to the system clipboard.",
    {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "Text to copy to the clipboard."}},
        "required": ["text"],
    },
    acts=True,
)
def clipboard_set(ctx: ToolContext, text: str) -> str:
    ok, err = _clipboard_set(text)
    return "✓ Copied to the clipboard." if ok else f"❌ Could not write to the clipboard: {err}"


TOOLS = [system_info, get_datetime]
DESKTOP_TOOLS = [open_url, open_path, open_application, search_files, clipboard_get, clipboard_set]
