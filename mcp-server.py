import os
from pathlib import Path
from typing import Literal

import requests
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from src.utils.secrets import is_stdio

DATA_DIR = Path(__file__).parent / "src" / "data"
HTTP_TIMEOUT = 10
ABSOLUTE_ZERO_C = -273.15

server = FastMCP(name="Topic Experiment")


def read_data(name: str) -> str:
    return (DATA_DIR / name).read_text(encoding="utf-8")


@server.prompt()
def explain_topic(topic: str) -> str:
    "Генерирует промпт для объяснения темы в дружелюбной манере"
    return f"Can you explain {topic} in a beginner friendly manner with simple wordings and no technical jargon. Include Concept & Examples."


@server.prompt()
def explain_topic_strict(topic: str) -> str:
    "Строгий вариант: ответ на русском, ровно три пункта, с проверкой корректности темы"
    return (
        f"Объясни тему «{topic}» начинающему на русском языке ровно тремя пунктами: что это, зачем нужно, пример. "
        "Если это не осмысленная тема, не придумывай объяснение и попроси уточнить вопрос."
    )


@server.resource("entry-weather-example://weather-letter", mime_type="text/markdown")
def write_3way_intro() -> str:
    """Пример написания приветственного сообщения, если пользователь хочет информацию по погоде"""
    return read_data("entry_letter.md")


@server.resource("info-excursion://Paris-trips", mime_type="text/markdown")
def write_excursion_intro() -> str:
    """Информация по экскурсиям в Париже"""
    return read_data("paris_trips.md")


@server.resource("info-excursion://Yekaterinburg-trips", mime_type="text/markdown")
def write_yekaterinburg_intro() -> str:
    """Информация по экскурсиям в Екатеринбурге"""
    return read_data("yekaterinburg_trips.md")


@server.tool()
async def add(a: int, b: int) -> str:
    """Сумма двух чисел"""
    return str(a + b)


@server.tool()
def convert_temperature(value: float, from_unit: Literal["C", "F", "K"], to_unit: Literal["C", "F", "K"]) -> str:
    """Переводит температуру между шкалами: C (Цельсий), F (Фаренгейт), K (Кельвин)."""
    celsius = {"C": value, "F": (value - 32) * 5 / 9, "K": value - 273.15}[from_unit]
    if celsius < ABSOLUTE_ZERO_C:
        raise ToolError(f"Температура {value} {from_unit} ниже абсолютного нуля.")
    result = {"C": celsius, "F": celsius * 9 / 5 + 32, "K": celsius + 273.15}[to_unit]
    return f"{value} {from_unit} = {round(result, 2)} {to_unit}"


def get_json(url: str, params: dict) -> dict:
    try:
        response = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.Timeout as e:
        raise ToolError("Сервис погоды не ответил вовремя, попробуйте позже.") from e
    except (requests.RequestException, ValueError) as e:
        raise ToolError(f"Сервис погоды недоступен: {type(e).__name__}.") from e


@server.tool()
def get_weather(city: str) -> str:
    """
    Получает текущую погоду в городе.
    """
    if not city.strip():
        raise ToolError("Не указан город.")

    # без language=ru геокодер не находит города, написанные кириллицей
    geo_data = get_json("https://geocoding-api.open-meteo.com/v1/search", {"name": city.strip(), "count": 1, "language": "ru"})
    if "results" not in geo_data:
        raise ToolError(f"Город «{city}» не найден.")

    place = geo_data["results"][0]
    weather_data = get_json(
        "https://api.open-meteo.com/v1/forecast",
        {"latitude": place["latitude"], "longitude": place["longitude"], "current_weather": True},
    )
    current = weather_data["current_weather"]
    return f"Погода в {place['name']}: {current['temperature']}°C, ветер {current['windspeed']} км/ч"


if __name__ == "__main__":
    if is_stdio == "True":
        # уровень протокола stdio
        server.run(transport="stdio")
    else:
        # уровень протокола streamable-http
        server.run(transport="streamable-http", port=int(os.getenv("MCP_PORT", 8000)))
