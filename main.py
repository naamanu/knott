import asyncio
import os
from dotenv import load_dotenv

from knott.errors import ResilientAgent
from knott.tool_agent import ToolAgent
from knott.tools import ToolRegistry, calculator, web_search
from knott.base import AgentConfig, AgentError


async def main():
    # Load environment
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        print("Please set ANTHROPIC_API_KEY environment variable")
        return

    # Create tool registry
    tools = ToolRegistry()
    tools.register(calculator)
    tools.register(web_search)

    # Configure agent
    config = AgentConfig(
        name="Assistant",
        system_prompt="""You are a helpful AI assistant with access to tools.
When asked to perform calculations, use the calculator tool.
Always explain your reasoning step by step.""",
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        max_iterations=10,
    )

    # Create agent with tools
    agent = ToolAgent(api_key, tools, config)

    # Wrap with retry logic
    resilient_agent = ResilientAgent(agent)

    print("Agent ready. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("> ").strip()

            if user_input.lower() == "quit":
                break

            if not user_input:
                continue

            response = await resilient_agent.run(user_input)
            print(f"\nAssistant: {response}\n")

        except AgentError as e:
            print(f"\nError: {e}\n")
        except KeyboardInterrupt:
            break

    print("Goodbye!")


if __name__ == "__main__":
    asyncio.run(main())
