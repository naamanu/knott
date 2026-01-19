import json
import re

import anthropic
from typing import TypeVar, Type, Optional
from pydantic import BaseModel, Field, ValidationError

from knott.base import Message, AgentConfig, AgentError, Role, Agent

T = TypeVar("T", bound=BaseModel)


class TaskPlan(BaseModel):
    """Structured task plan output."""

    goal: str = Field(description="The main goal to achieve")
    steps: list[str] = Field(description="Steps to complete the goal")
    estimated_complexity: str = Field(description="low, medium, or high")
    dependencies: list[str] = Field(default_factory=list)


class CodeReview(BaseModel):
    """Structured code review output."""

    summary: str
    issues: list[str]
    suggestions: list[str]
    approval: bool
    confidence: float = Field(ge=0, le=1)


def extract_json(text: str) -> str:
    """Extract JSON from LLM response."""
    # Try markdown code block first
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if json_match:
        return json_match.group(1).strip()

    # Try to find raw JSON
    brace_start = text.find("{")
    if brace_start != -1:
        depth = 0
        for i, char in enumerate(text[brace_start:], brace_start):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start : i + 1]

    return text


def parse_structured(response: str, model: Type[T]) -> T:
    """Parse LLM response into a Pydantic model."""
    json_str = extract_json(response)

    try:
        data = json.loads(json_str)
        return model(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        raise AgentError(f"Failed to parse response: {e}")


class StructuredAgent(Agent):
    """Agent that returns structured output."""

    def __init__(
        self,
        api_key: str,
        output_model: Type[T],
        config: Optional[AgentConfig] = None,
    ):
        super().__init__(config or AgentConfig())
        self.client = anthropic.Anthropic(api_key=api_key)
        self.output_model = output_model

    async def run(self, input_text: str) -> T:
        """Run and return structured output."""
        # Build prompt with schema
        schema = self.output_model.model_json_schema()
        prompt = f"""{input_text}

Respond with JSON matching this schema:
```json
{json.dumps(schema, indent=2)}
```"""

        self.messages.append(Message(role=Role.USER, content=prompt))

        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            messages=[
                {"role": msg.role.value, "content": msg.content}
                for msg in self.messages
                if msg.role != Role.SYSTEM
            ],
        )

        text = response.content[0].text
        return parse_structured(text, self.output_model)
