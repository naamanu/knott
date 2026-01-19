import anthropic
import json

from knott.base import Agent, AgentConfig, Message, Role, AgentError
from knott.tools import ToolRegistry, ToolResult

from typing import Optional


class ToolAgent(Agent):
    """Agent that can use tools."""

    def __init__(
        self,
        api_key: str,
        tools: ToolRegistry,
        config: Optional[AgentConfig] = None,
    ):
        super().__init__(config or AgentConfig())
        self.client = anthropic.Anthropic(api_key=api_key)
        self.tools = tools

    async def run(self, input_text: str) -> str:
        """Process input, potentially using tools."""
        self.messages.append(Message(role=Role.USER, content=input_text))

        for iteration in range(self.config.max_iterations):
            # Call LLM with tools
            response = await self._call_llm_with_tools()

            # Check if we need to execute tools
            if response.stop_reason == "tool_use":
                # Execute all tool calls
                tool_results = await self._execute_tools(response)

                # Add results to conversation
                self._add_tool_results(response, tool_results)

            else:
                # No more tools, extract final response
                final_text = self._extract_text(response)
                self.messages.append(Message(role=Role.ASSISTANT, content=final_text))
                return final_text

        raise AgentError("Max iterations exceeded")

    async def _call_llm_with_tools(self):
        """Call LLM with tool definitions."""
        api_messages = [
            {"role": msg.role.value, "content": msg.content}
            for msg in self.messages
            if msg.role != Role.SYSTEM
        ]

        return self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            messages=api_messages,
            tools=self.tools.get_schemas(),
        )

    async def _execute_tools(self, response) -> list[tuple[str, ToolResult]]:
        """Execute all tool calls in the response."""
        results = []

        for block in response.content:
            if block.type == "tool_use":
                result = await self.tools.execute(block.name, **block.input)
                results.append((block.id, result))

        return results

    def _add_tool_results(self, response, results: list[tuple[str, ToolResult]]):
        """Add tool results to the conversation."""
        # Add assistant message with tool use
        self.messages.append(
            Message(role=Role.ASSISTANT, content=str([{"tool": r[0]} for r in results]))
        )

        # Add tool results as user message
        tool_results_content = []
        for tool_id, result in results:
            tool_results_content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result.output
                    if result.success
                    else f"Error: {result.error}",
                }
            )

        # This would need special handling in the actual API call
        self.messages.append(
            Message(role=Role.USER, content=json.dumps(tool_results_content))
        )

    def _extract_text(self, response) -> str:
        """Extract text from response."""
        for block in response.content:
            if hasattr(block, "text"):
                return block.text
        return ""
