"""flair 3.0 — assistente AI agentico su DeepSeek, OpenAI o un endpoint locale.

Architettura: un solo motore agentico append-only (cache del prefisso), provider
intercambiabili, un solo agente con tutti i tool (più un sub-agente esploratore in
sola lettura, a contesto isolato).
"""

from .config import Config, load_config
from .core import Agent, AgentResult, Conversation, Tool, Toolset
from .llm import create_provider

__version__ = "3.0.0"
__all__ = ["Config", "load_config", "create_provider", "Agent", "AgentResult", "Conversation", "Toolset", "Tool", "__version__"]
