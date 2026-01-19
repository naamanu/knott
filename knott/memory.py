import anthropic


from abc import ABC, abstractmethod
from collections import deque
from typing import Optional

from knott.base import Message, Agent, AgentConfig, Role


class Memory(ABC):
    """Abstract base class for memory implementations."""

    @abstractmethod
    async def store(self, message: Message) -> None:
        """Store a message."""
        pass

    @abstractmethod
    async def retrieve(self, limit: int = 20) -> list[Message]:
        """Retrieve recent messages."""
        pass

    @abstractmethod
    async def search(self, query: str, limit: int = 5) -> list[Message]:
        """Search for relevant messages."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all messages."""
        pass


class SlidingWindowMemory(Memory):
    """Memory with sliding window for context management."""

    def __init__(self, max_messages: int = 50, max_tokens: int = 8000):
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.messages: deque[Message] = deque(maxlen=max_messages)

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation."""
        return len(text) // 4

    def _total_tokens(self) -> int:
        return sum(self._estimate_tokens(m.content) for m in self.messages)

    async def store(self, message: Message) -> None:
        self.messages.append(message)

        # Trim if over token limit
        while self._total_tokens() > self.max_tokens and len(self.messages) > 1:
            # Keep system message if present
            if self.messages[0].role == Role.SYSTEM:
                if len(self.messages) > 1:
                    # Remove second message (oldest non-system)
                    del self.messages[1]
            else:
                self.messages.popleft()

    async def retrieve(self, limit: int = 20) -> list[Message]:
        return list(self.messages)[-limit:]

    async def search(self, query: str, limit: int = 5) -> list[Message]:
        """Simple keyword search."""
        query_lower = query.lower()
        results = [m for m in self.messages if query_lower in m.content.lower()]
        return results[-limit:]

    async def clear(self) -> None:
        self.messages.clear()


class SummarizingMemory(Memory):
    """Memory that summarizes old messages to save context."""

    def __init__(
        self,
        client: anthropic.Anthropic,
        max_messages: int = 20,
        summary_threshold: int = 15,
    ):
        self.client = client
        self.max_messages = max_messages
        self.summary_threshold = summary_threshold
        self.messages: list[Message] = []
        self.summary: Optional[str] = None

    async def store(self, message: Message) -> None:
        self.messages.append(message)

        if len(self.messages) >= self.summary_threshold:
            await self._summarize_old_messages()

    async def _summarize_old_messages(self):
        """Summarize older messages to compress context."""
        # Keep recent messages
        recent = self.messages[-5:]
        old = self.messages[:-5]

        if not old:
            return

        # Create summary of old messages
        old_text = "\n".join([f"{m.role.value}: {m.content}" for m in old])

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[
                {
                    "role": "user",
                    "content": f"Summarize this conversation briefly:\n{old_text}",
                }
            ],
        )

        self.summary = response.content[0].text
        self.messages = recent

    async def retrieve(self, limit: int = 20) -> list[Message]:
        messages = []

        if self.summary:
            messages.append(
                Message(
                    role=Role.SYSTEM,
                    content=f"Previous conversation summary: {self.summary}",
                )
            )

        messages.extend(self.messages[-limit:])
        return messages

    async def search(self, query: str, limit: int = 5) -> list[Message]:
        query_lower = query.lower()
        return [m for m in self.messages if query_lower in m.content.lower()][-limit:]

    async def clear(self) -> None:
        self.messages.clear()
        self.summary = None


class MemoryAgent(Agent):
    """Agent with pluggable memory."""

    def __init__(
        self,
        api_key: str,
        memory: Memory,
        config: Optional[AgentConfig] = None,
    ):
        super().__init__(config or AgentConfig())
        self.client = anthropic.Anthropic(api_key=api_key)
        self.memory = memory

    async def run(self, input_text: str) -> str:
        # Store user message
        user_msg = Message(role=Role.USER, content=input_text)
        await self.memory.store(user_msg)

        # Get context from memory
        context = await self.memory.retrieve()

        # Call LLM
        api_messages = [
            {"role": m.role.value, "content": m.content}
            for m in context
            if m.role != Role.SYSTEM
        ]

        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            messages=api_messages,
        )

        assistant_text = response.content[0].text

        # Store response
        await self.memory.store(Message(role=Role.ASSISTANT, content=assistant_text))

        return assistant_text
