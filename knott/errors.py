import asyncio
import anthropic

from knott.base import LLMError, Agent, AgentError

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)


class RetryConfig:
    """Configuration for retry behavior."""

    max_attempts: int = 3
    min_wait: float = 0.5
    max_wait: float = 30.0
    multiplier: float = 2.0


def with_retry(config: RetryConfig = RetryConfig()):
    """Decorator for retrying async functions."""
    return retry(
        stop=stop_after_attempt(config.max_attempts),
        wait=wait_exponential(
            multiplier=config.multiplier,
            min=config.min_wait,
            max=config.max_wait,
        ),
        retry=retry_if_exception_type((LLMError, anthropic.APIError)),
    )


class ResilientAgent(Agent):
    """Agent with built-in retry logic."""

    def __init__(
        self,
        inner_agent: Agent,
        retry_config: RetryConfig = RetryConfig(),
    ):
        self._inner = inner_agent
        self.retry_config = retry_config

    @property
    def config(self):
        return self._inner.config

    @property
    def name(self):
        return self._inner.name

    @with_retry()
    async def run(self, input_text: str) -> str:
        """Run with automatic retries."""
        return await self._inner.run(input_text)

    def reset(self):
        self._inner.reset()


# Context manager for timeout
class Timeout:
    """Async timeout context manager."""

    def __init__(self, seconds: float):
        self.seconds = seconds

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def run(self, coro):
        """Run coroutine with timeout."""
        return await asyncio.wait_for(coro, timeout=self.seconds)


# Usage example
async def run_with_timeout(agent: Agent, input_text: str, timeout: float = 30.0):
    """Run agent with timeout."""
    try:
        async with Timeout(timeout) as t:
            return await t.run(agent.run(input_text))
    except asyncio.TimeoutError:
        raise AgentError(f"Agent timed out after {timeout} seconds")
