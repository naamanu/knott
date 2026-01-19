from typing import AsyncIterator
from anthropic import Anthropic
from knott.base import Agent, AgentConfig, LLMError, Message, Role


class BasicAgent(Agent):
    """A simple conversational agent"""

    def __init__(self, api_key: str, config: AgentConfig | None = None):
        super().__init__(config or AgentConfig())
        self.client = Anthropic(api_key=api_key)

    async def run(self, input_text: str) -> str:
        self.messages.append(Message(role=Role.USER, content=input_text))
        response = await self._call_llm()

        self.messages.append(Message(role=Role.ASSISTANT, content=response))

        return response

    async def _call_llm(self) -> str:
        """All llm API"""

        try:
            api_msgs = [
                {"role": msg.role.value, "content": msg.content}
                for msg in self.messages
                if msg.role != Role.SYSTEM
            ]

            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                system=self.config.system_prompt,
                messages=api_msgs,
            )

            return response.content[0].text
        except Exception as e:
            raise LLMError(f"API error: {e}")

    async def run_streaming(self, input_text: str) -> AsyncIterator[str]:
        """Stream response token by token"""
        self.messages.append(Message(role=Role.USER, content=input_text))

        api_messages = [
            {"role": msg.role.value, "content": msg.content}
            for msg in self.messages
            if msg.role != Role.SYSTEM
        ]

        full_response = ""
        with self.client.messages.stream(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            messages=api_messages,
        ) as stream:
            for text in stream.text_stream:
                full_response += text
                yield text

        self.messages.append(Message(role=Role.ASSISTANT, content=full_response))
