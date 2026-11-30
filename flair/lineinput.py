"""Lettura dei messaggi nel REPL: cronologia e più righe, con la sola libreria standard.

PIÙ RIGHE — ovunque. Una riga che contiene solo tre virgolette apre un blocco; tutto
ciò che segue, digitato o incollato, fa parte dello stesso messaggio fino alla riga
di chiusura. È esplicito e deterministico: nessun tentativo di indovinare un
incolla dai tempi di arrivo dei tasti, che su Windows non sarebbe verificabile. E
niente «barra rovesciata a fine riga»: un percorso Windows che termina con `\\` la
attiverebbe per sbaglio.

CRONOLOGIA — dove esiste `readline`, cioè Linux e macOS: frecce su/giù tra i
messaggi delle sessioni precedenti, e modifica della riga. Su Windows il modulo non
c'è e non si tenta di imitarlo: la console offre già le frecce dentro la sessione,
e resta così.

`readline` viene caricato SOLO da `enable_history`, cioè nel REPL interattivo. Alla
sua inizializzazione può scrivere sequenze di controllo sul terminale: in
un'esecuzione non presidiata finirebbero dentro l'uscita JSON.
"""
from __future__ import annotations

import atexit
import os
import re
import sys
from pathlib import Path

BLOCK = '"""'
_HISTORY_MAX = 1000
_CONTINUATION = "[dim]...[/dim] "       # ASCII puro: stampabile su qualunque terminale
# Le sequenze di stile che rich emette per il prompt. A readline vanno segnalate
# come «non stampabili» (\001…\002), altrimenti sbaglia la larghezza del prompt e
# lo sovrascrive quando ridisegna la riga — per esempio richiamando la cronologia.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

_readline = None      # il modulo, una volta attivato


def enable_history(path: Path) -> bool:
    """Attiva cronologia e modifica della riga, se possibile. False quando non c'è
    nulla da attivare: niente `readline` (Windows) o niente terminale (pipe, test)."""
    global _readline
    # Confronto LETTERALE sulla piattaforma: è la forma che anche il type-checker
    # sa restringere, e su Windows `readline` semplicemente non esiste.
    if sys.platform == "win32" or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        import readline
    except ImportError:                        # Python compilato senza readline
        return False
    try:
        readline.read_history_file(path)
    except OSError:
        pass                                   # primo avvio, o file illeggibile: si parte vuoti
    readline.set_history_length(_HISTORY_MAX)
    # In cronologia solo i messaggi del REPL: le risposte alle conferme («y», «n»)
    # passano anch'esse da input() e la riempirebbero di rumore.
    readline.set_auto_history(False)
    atexit.register(_save, readline, path)
    _readline = readline
    return True


def _save(readline, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(path)
        os.chmod(path, 0o600)                  # i messaggi possono contenere dati riservati
    except OSError:
        pass


def _remember(line: str) -> None:
    if _readline is None or not line.strip():
        return
    last = _readline.get_history_item(_readline.get_current_history_length())
    if line != last:                           # niente doppioni consecutivi
        _readline.add_history(line)


def readline_prompt(rendered: str, encoding: str | None = None) -> str:
    """Il prompt già reso da rich, pronto per `input()`: sequenze di stile marcate per
    readline, e nessun carattere che il terminale non sappia rappresentare.

    `input()` codifica il prompt con la codifica del terminale e, a differenza di
    rich, non ripiega: su una locale ASCII (un server raggiunto con LANG=C) il `▶`
    del prompt farebbe cadere il REPL al primo messaggio. Qui diventa `?`."""
    encoding = encoding or sys.stdout.encoding or "utf-8"
    safe = rendered.encode(encoding, "replace").decode(encoding)
    return _ANSI.sub(lambda m: f"\001{m.group()}\002", safe)


def _read_line(console, markup: str) -> str:
    if _readline is None:
        return console.input(markup)           # il percorso di sempre
    # Con readline attivo il prompt va passato a input(), non stampato prima:
    # readline deve sapere che c'è, o lo cancella ridisegnando la riga.
    with console.capture() as capture:
        console.print(markup, end="")
    return input(readline_prompt(capture.get()))


def read_message(console, markup: str) -> str:
    """Un messaggio dell'utente: una riga, oppure un blocco tra due righe di tre
    virgolette. Ctrl-C dentro un blocco lo annulla (messaggio vuoto) senza uscire
    dal REPL; al prompt normale si propaga, come sempre."""
    first = _read_line(console, markup)
    if first.strip() != BLOCK:
        _remember(first)
        return first
    lines: list[str] = []
    try:
        while (line := _read_line(console, _CONTINUATION)).strip() != BLOCK:
            lines.append(line)
    except KeyboardInterrupt:
        console.print("\n[dim]block cancelled.[/dim]")
        return ""
    return "\n".join(lines)
