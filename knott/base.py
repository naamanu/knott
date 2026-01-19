from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """A message in a conversation"""

    role: Role
    content: str


@dataclass
class AgentConfig:
    """Basic config for an Agent"""

    name: str = "Agent"
    system_prompt: str = "A helpful AI assistant"
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    temperature: float = 0.7
    max_iterations: int = 10


class AgentError(Exception):
    """Base exception for agent errors"""

    pass


class LLMError(AgentError):
    """Error from LLM API."""

    pass


class ToolError(AgentError):
    """Error executing a tool."""

    pass


class Agent(ABC):
    """Abstract class for agents."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.messages: list[Message] = []
        self._setup()

    def _setup(self):
        """Intialize agent with system prompt"""
        self.messages = [Message(role=Role.SYSTEM, content=self.config.system_prompt)]

    @abstractmethod
    async def run(self, input_text: str) -> str:
        """Process input and returns a response"""
        pass

    def reset(self):
        """Reset agent state"""
        self._setup()

    @property
    def name(self) -> str:
        return self.config.name
