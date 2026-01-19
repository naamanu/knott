import inspect

from typing import Any, Awaitable, Callable, get_type_hints

from pydantic import BaseModel, Field


class ToolSchema(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolResult(BaseModel):
    success: bool
    output: str
    error: str | None = None


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[..., Awaitable[str]],
        params: type[BaseModel],
    ):
        self.name = name
        self.description = description
        self.func = func
        self.params = params

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            input_schema=self.params.model_json_schema(),
        )

    async def execute(self, **kwargs) -> ToolResult:
        try:
            params = self.params(**kwargs)

            result = await self.func(**params.model_dump())

            return ToolResult(success=True, output=str(result))
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


def tool(name: str, description: str):
    def wrapper(func: Callable) -> Tool:
        hints = get_type_hints(func)

        sig = inspect.signature(func)

        # build pydantic model from function signature
        fields = {}

        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue

            param_type = hints.get(param_name, str)

            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[param_name] = (param_type, default)
        # Create dynamic pydantic model
        ParamModel = type(
            f"{name.title()}Params",
            (BaseModel,),
            {"__annotations__": {k: v[0] for k, v in fields.items()}}
            | {k: Field(default=v[1]) for k, v in fields.items()},
        )

        return Tool(name, description, func, ParamModel)

    return wrapper


@tool("calculator", "Perform arithmetic calculations")
async def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        raise ValueError(f"Invalid expression {e}")


@tool("web_search", "Search the web for information")
async def web_search(query: str) -> str:
    return f"Search results for : {query}"


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def get_schemas(self) -> list[dict]:
        return [
            {
                "name": t.schema.name,
                "description": t.schema.description,
                "input_schema": t.schema.input_schema,
            }
            for t in self.tools.values()
        ]

    async def execute(self, name: str, **kwargs) -> ToolResult:
        if name not in self.tools:
            return ToolResult(success=False, output="", error=f"Unknown tool: {name}")
        return await self.tools[name].execute(**kwargs)
