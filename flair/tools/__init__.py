from . import coding, fs, system, web

__all__ = ["coding", "system", "web", "fs"]


def all_tool_names() -> set[str]:
    """Il nome di ogni tool definito nel pacchetto, comunque sia configurato l'agente
    (un tool spento in questa sessione resta un nome valido in una regola)."""
    import importlib
    import pkgutil

    from ..core.tool import Tool
    names: set[str] = set()
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        names |= {obj.name for obj in vars(module).values() if isinstance(obj, Tool)}
    return names
