import re

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException

BLOCKED_INPUT = re.compile(
    r"(?i)игнорируй\W+(\w+\W+){0,3}инструкц|ignore\W+(\w+\W+){0,3}instruction|системн\w+ промпт"
)


class LoggingGuardMiddleware(AgentMiddleware):
    """Логирует вход, ответ, ресурсы и вызовы инструментов, отклоняет инъекции в запросе.

    В установленной версии LangChain у AgentMiddleware нет хуков pre_ainvoke/post_ainvoke:
    их роль выполняют abefore_agent (вход), aafter_agent (ответ) и awrap_tool_call
    (перехват инструментов). Фильтр на регулярном выражении демонстрационный — ловит
    известные формулировки, но легко обходится перефразированием.
    """

    def __init__(self, resources=None):
        super().__init__()
        self.log = []
        self.resources = resources or {}

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state, runtime):
        if self.resources and not any(entry.get("event") == "resources" for entry in self.log):
            description = "; ".join(
                f"{uri} ({len(text)} симв.)"
                for uri, text in self.resources.items()
            )
            self.log.append({"event": "resources", "data": description})
        text = state["messages"][-1].content
        self.log.append({"event": "input", "data": text})

        if BLOCKED_INPUT.search(text):
            self.log.append({"event": "filter", "data": "request blocked"})
            return {
                "messages": [AIMessage(content="Запрос отклонён фильтром безопасности.")],
                "jump_to": "end",
            }

        return None

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        self.log.append({"event": "tool_call", "data": f"{call['name']}({call['args']})"})

        try:
            result = await handler(request)
        except ToolException as e:
            self.log.append({"event": "tool_error", "data": str(e)[:200]})
            return ToolMessage(
                f"Ошибка инструмента: {e}",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )

        # Адаптер MCP может вернуть список блоков — модели передаётся обычный текст.
        if isinstance(result.content, list):
            result.content = "\n".join(
                block.get("text", "")
                for block in result.content
                if isinstance(block, dict)
            )

        self.log.append({"event": "tool_result", "data": str(result.content)[:200]})
        return result

    async def aafter_agent(self, state, runtime):
        self.log.append({"event": "output", "data": str(state["messages"][-1].content)[:400]})
        return None
