# STEP 05 1장 — 도구 호출을 한 차례 따라간다. 실행하면 LLM 호출 비용이 든다.
import argparse
import asyncio

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.agent.tools import add_business_days, count_business_days, today
from app.llm import chat_model


async def main(
    question: str = "2026-12-04에 출장에서 돌아왔어. 5영업일 뒤가 며칠이야?",
    tools: tuple[BaseTool, ...] = (add_business_days,),
) -> None:
    tools_by_name = {tool.name: tool for tool in tools}
    llm_with_tools = chat_model.bind_tools(list(tools))
    messages: list[BaseMessage] = [HumanMessage(question)]

    ai = await llm_with_tools.ainvoke(messages)
    print("text      :", repr(ai.text))
    print("tool_calls:", ai.tool_calls)
    if not ai.tool_calls:
        return

    messages.append(ai)
    for call in ai.tool_calls:
        result = tools_by_name[call["name"]].invoke(call["args"])
        print("도구 결과 :", result)
        messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    final = await llm_with_tools.ainvoke(messages)
    if final.tool_calls:
        print("추가 도구 요청:", final.tool_calls)
    else:
        print("최종 답   :", final.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="한 차례의 도구 호출을 확인합니다.")
    parser.add_argument("case", choices=["example", "today", "count", "short"], nargs="?", default="example")
    case = parser.parse_args().case
    if case == "count":
        demo = main("2026-12-01부터 2026-12-31까지 영업일이 며칠이야?", (count_business_days,))
    elif case in {"today", "short"}:
        days_tool = add_business_days
        if case == "short":
            days_tool = add_business_days.model_copy(update={"description": "날짜 계산"})
        demo = main("오늘부터 3영업일 뒤는?", (days_tool, today))
    else:
        demo = main()
    asyncio.run(demo)
