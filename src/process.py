import os
import sys
from pathlib import Path

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_gigachat import GigaChat
from loguru import logger

import src.utils.secrets  # noqa: F401 — загружает .env

PROJECT_DIR = Path(__file__).resolve().parent.parent

def get_tools_used(response):
    """
    Извлекает информацию об инструментах, использованных в ответе агента.
    """
    tools = []
    for m in response["messages"]:
        if isinstance(m, ToolMessage):
            tools.append({
                "name": m.name,         
                "result": m.content,   
                "tool_call_id": m.tool_call_id 
            })
    return tools

def get_resource_content(resources):
    """
    Извлекает содержимое ресурса с определенным URI из списка ресурсов.
    """
    for blob in resources:
        logger.info(f"URI: {blob.metadata['uri']}, MIME type: {blob.mimetype}")
        if str(blob.metadata['uri']) == "entry-weather-example://weather-letter":
            content = blob.as_string()
            return content
    return None

def client_setup():
    client = MultiServerMCPClient(
        {
            "main": {
                "transport": "stdio", 
                "command": sys.executable,
                "args": [str(PROJECT_DIR / "mcp-server.py")],
                "cwd": str(PROJECT_DIR),
                # без IS_STDIO сервер запустится как HTTP, и клиент будет ждать его бесконечно
                "env": {**os.environ, "IS_STDIO": "True"},
            },
        }
    )
    return client

def model_setup():
    model = GigaChat(
        credentials=os.getenv("GIGACHAT_CREDENTIALS"),
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        model=os.getenv("GIGACHAT_MODEL", "GigaChat"),
        temperature=0.1,
        # корневой сертификат НУЦ Минцифры, которым подписан GigaChat, нет в стандартном bundle
        verify_ssl_certs=False,
    )
    return model