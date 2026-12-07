"""Regole di permesso sui tool, valutate dall'harness — non dal modello.

Senza regole la scelta era binaria: approvare tutto (`--yes`) o niente
(`--read-only`), e un'esecuzione senza umano si fermava al primo tool da
confermare. Le regole dicono cosa è permesso e cosa no, una volta per tutte:

    run_command(git status*)      il tool, quando il suo argomento combacia
    edit_file(docs/*)             idem, sul percorso
    web_fetch                     l'intero tool

`*` è un jolly (stile glob). L'argomento confrontato è il comando per i tool che
ne eseguono uno, il percorso per quelli che agiscono su un file: relativo alla
cartella di lavoro se il file sta lì dentro, assoluto altrimenti — in qualunque
modo il modello lo abbia scritto.

Ordine: NEGA vince su tutto (anche su `--yes`), poi PERMETTI, altrimenti si chiede
— o, in un'esecuzione non presidiata, si rifiuta e l'agente prosegue.

Da dove vengono: solo dalla configurazione di flair (FLAIR_ALLOW / FLAIR_DENY) o
dalla riga di comando. Mai da un file del progetto: un repository clonato non
deve potersi concedere permessi da solo.

Le regole agiscono all'ESECUZIONE: l'elenco dei tool inviato al modello non
cambia, quindi il prefisso in cache resta valido.
"""
from __future__ import annotations

import fnmatch
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

_RULE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?$", re.S)

# In un comando, ciascuno di questi può accodarne o incapsularne un altro:
# `git status; rm -rf x`, `git status && …`, `$(…)`, una redirezione su un file.
# Una regola PERMETTI con un modello non vale per comandi che li contengono —
# altrimenti `run_command(git status*)` autorizzerebbe qualunque cosa ci venga
# attaccata dietro. Quei comandi tornano alla conferma.
_SHELL_META = re.compile(r"[;&|<>`\n\r]|\$\(")


@dataclass(frozen=True)
class Rule:
    tool: str
    pattern: str | None = None      # None = l'intero tool

    def __str__(self) -> str:
        return self.tool if self.pattern is None else f"{self.tool}({self.pattern})"


def parse_rules(text: str | None) -> tuple[Rule, ...]:
    """Regole separate da `;` o da a capo. Un `;` dentro le parentesi appartiene al
    modello. Solleva ValueError su una regola malformata: una regola NEGA scritta
    male che non nega nulla è peggio di un errore all'avvio."""
    rules: list[Rule] = []
    depth, chunk = 0, ""
    for ch in (text or "") + ";":
        if ch in ";\n" and depth == 0:
            if chunk.strip():
                m = _RULE.match(chunk.strip())
                if not m:
                    raise ValueError(f"invalid permission rule {chunk.strip()!r} "
                                     "(expected: tool  or  tool(pattern))")
                rules.append(Rule(m.group(1), m.group(2).strip() if m.group(2) is not None else None))
            chunk = ""
            continue
        depth += (ch == "(") - (ch == ")")
        chunk += ch
    if chunk.strip():
        # Una parentesi mai chiusa inghiotte il separatore finale: senza questo
        # controllo la regola sparirebbe in silenzio.
        raise ValueError(f"invalid permission rule {chunk.strip().rstrip(';').strip()!r} "
                         "(unbalanced parentheses)")
    return tuple(rules)


def _target(args: dict) -> tuple[str | None, bool]:
    """L'argomento su cui si confronta il modello, e se è un comando."""
    for key in ("command", "script"):
        if isinstance(args.get(key), str):
            return args[key].strip(), True
    path = args.get("path")
    if isinstance(path, str):
        # Normalizzato: `docs/../secrets/x` non deve passare per `docs/*`.
        return posixpath.normpath(path.replace("\\", "/")), False
    return None, False


def _on_disk(path: str, root: Path) -> str:
    """Lo stesso percorso come sta davvero su disco, nella forma in cui si scrive una
    regola: relativo alla cartella di lavoro se il file è lì dentro, assoluto
    altrimenti. Un file si può indicare in più modi — assoluto, con `~`, passando
    da un link simbolico — e una regola deve valere per tutti: NEGA
    `edit_file(secrets/*)` non fermava `/home/me/progetto/secrets/chiave.pem`."""
    try:
        p = Path(path).expanduser()
        full = (p if p.is_absolute() else root / p).resolve()
    except (OSError, RuntimeError, ValueError):
        return path                 # non è un percorso valido: lo rifiuterà il tool
    try:
        return full.relative_to(root).as_posix()
    except ValueError:
        return full.as_posix()


@dataclass(frozen=True)
class Permissions:
    allow: tuple[Rule, ...] = ()
    deny: tuple[Rule, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.allow or self.deny)

    def decide(self, name: str, args: dict, root: Path | None = None) -> str | None:
        """'deny', 'allow', oppure None quando nessuna regola si pronuncia. Con `root`
        (la cartella di lavoro) i percorsi si confrontano per ciò che indicano su
        disco, non per come sono scritti."""
        if not self:
            return None
        written, is_command = _target(args)
        target = written
        if root is not None and written is not None and not is_command:
            target = _on_disk(written, root)
        # NEGA guarda il percorso com'è scritto E com'è su disco: basta una delle due.
        # PERMETTI solo com'è su disco: `docs/link/x` non passa per `docs/*` se il
        # link porta altrove.
        for rule in self.deny:
            if self._matches(rule, name, written) or self._matches(rule, name, target):
                return "deny"
        for rule in self.allow:
            if rule.pattern is not None and is_command and target and _SHELL_META.search(target):
                continue
            if self._matches(rule, name, target):
                return "allow"
        return None

    @staticmethod
    def _matches(rule: Rule, name: str, target: str | None) -> bool:
        if rule.tool != name:
            return False
        if rule.pattern is None:
            return True
        # fnmatch (non fnmatchcase): su Windows il confronto ignora le maiuscole,
        # come fanno lì percorsi e comandi; altrove resta sensibile.
        return target is not None and fnmatch.fnmatch(target, rule.pattern)

    def unknown_tools(self, known: set[str]) -> list[str]:
        """Nomi di tool citati dalle regole che non esistono: un refuso in una
        regola NEGA la renderebbe inerte in silenzio."""
        return sorted({r.tool for r in (*self.allow, *self.deny)} - known)

    def extended(self, allow: tuple[Rule, ...] = (), deny: tuple[Rule, ...] = ()) -> Permissions:
        return Permissions(allow=(*self.allow, *allow), deny=(*self.deny, *deny))
