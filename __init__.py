"""Local agent runtime for Ministral.

This package intentionally has no model or Weaviate dependency. The model is
provided through an adapter callable, and persistent state is stored in SQLite.
"""

from .agent import Agent, AgentConfig
from .checkpoint import CheckpointStore
from .command_runner import BubblewrapCommandRunner, CommandResult
from .context import ConversationContext
from .dispatcher import ToolDispatcher, ToolError
from .filesystem import ProjectFilesystem, ProjectPathError

__all__ = [
    "Agent",
    "AgentConfig",
    "BubblewrapCommandRunner",
    "CheckpointStore",
    "CommandResult",
    "ConversationContext",
    "ProjectFilesystem",
    "ProjectPathError",
    "ToolDispatcher",
    "ToolError",
]
