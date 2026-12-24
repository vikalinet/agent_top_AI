import asyncio
from langchain.agents import create_agent
from loguru import logger

from src.process import get_tools_used, get_resource_content, model_setup, client_setup
from src.agent import LoggingGuardMiddleware

async def main():
    # Инициализация клиента и модели
    client = client_setup()
    model = model_setup()
    
    # Используем инструменты, предоставленные сервером
    tools = await client.get_tools()
    logger.info(f"Доступные инструменты: {tools}")
    
    # Используем ресурсы для доп контекста
    # ресурсы есть только у нашего сервера, поэтому берём их только из "main"
    resources = await client.get_resources("main")
    logger.info(f"Доступные ресурсы: {resources}")
    
    weather_prompt = get_resource_content(resources)
    logger.info(f"Приветствие для инструмента погоды: {weather_prompt}\n")
    resources_map = {str(blob.metadata["uri"]): blob.as_string() for blob in resources}
    excursions_prompt = resources_map.get("info-excursion://Yekaterinburg-trips", "")
    logger.info(f"Справочник экскурсий: {len(excursions_prompt)} символов\n")
    
    middleware = LoggingGuardMiddleware(
        resources={
            "entry-weather-example://weather-letter": weather_prompt or "",
            "info-excursion://Yekaterinburg-trips": excursions_prompt,
        }
    )
    agent = create_agent(
        model=model,
        tools = tools,
        system_prompt=f'Ты - ассистент, который может использовать инструменты для выполнения задач. Если выбран инструмент по погоде - get_weather, то используй приветствие: {weather_prompt}. Справочник экскурсий: {excursions_prompt}',
        middleware=[middleware],
    )
    math_response = await agent.ainvoke(
    {"messages": [("user", "сколько будет 2 + 2?")]}
)
    weather_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Какая сегодня погода в Yekaterinburg?"}]}
    )
    logger.info(f'Ответ по математике: {math_response["messages"][-1].content}\n')
    logger.info(f'Использованные инструменты: {get_tools_used(math_response)}\n')
    
    logger.info(f'Ответ по погоде: {weather_response["messages"][-1].content}\n')
    logger.info(f'Использованные инструменты: {get_tools_used(weather_response)}\n')
    
    # Prompt с сервера: explain_topic используется как system_prompt отдельного агента
    prompt_messages = await client.get_prompt("main", "explain_topic", arguments={"topic": "рекурсия"})
    prompt_text = prompt_messages[0].content
    logger.info(f"Prompt explain_topic: {prompt_text}\n")
    prompt_agent = create_agent(model=model, tools=[], system_prompt=prompt_text)
    prompt_response = await prompt_agent.ainvoke(
        {"messages": [{"role": "user", "content": "Что такое рекурсия?"}]}
    )
    logger.info(f'Ответ с prompt explain_topic: {prompt_response["messages"][-1].content}\n')
    logger.info(f"Журнал middleware: {middleware.log}\n")

if __name__ == "__main__":
    asyncio.run(main())