# STEP 05 2장 — 모델 판단 → 도구 실행 → 결과 전달을 반복한다 (LLM 호출 비용이 든다).
import asyncio
import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.tools import add_business_days, today
from app.config import AGENT_MAX_STEPS
from app.llm import chat_model

TOOLS = {tool.name: tool for tool in (today, add_business_days)}
MODEL = chat_model.bind_tools(list(TOOLS.values()))
QUESTIONS = [
    "안녕하세요",
    "12월 4일과 12월 11일에서 각각 5영업일 뒤는 며칠이야?",
    "오늘부터 5영업일 뒤가 언제야?",
]


async def run_agent(question: str) -> str:
    messages: list[BaseMessage] = [
        SystemMessage("당신은 회사 업무 도우미입니다. 날짜는 반드시 도구로 확인하고 존댓말로 답하세요."),
        HumanMessage(question),
    ]
    seen: set[tuple[str, str]] = set()
    for step in range(1, AGENT_MAX_STEPS + 1):
        response = await MODEL.ainvoke(messages)
        messages.append(response)
        if not response.tool_calls:
            print(f"[{step}] 답: {response.text}")
            return response.text

        for call in response.tool_calls:
            name, args = call["name"], call["args"]
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if key in seen:
                print(f"[{step}] 같은 작업을 반복해 멈췄습니다.")
                return "같은 작업을 반복해 멈췄습니다."
            seen.add(key)

            tool = TOOLS.get(name)
            if tool is None:
                result = f"오류: '{name}' 도구가 없습니다."
            else:
                try:
                    result = await tool.ainvoke(args)
                except Exception as error:  # 도구 실패도 관찰 결과로 모델에 전달한다.
                    result = f"오류: {type(error).__name__}: {error}"
            print(f"[{step}] {name}({args}) → {result}")
            messages.append(ToolMessage(result, tool_call_id=call["id"]))

    print("최대 단계 수에 도달해 멈췄습니다.")
    return "최대 단계 수에 도달해 멈췄습니다."


async def main() -> None:
    for question in QUESTIONS:
        print(f"\nQ. {question}")
        await run_agent(question)


if __name__ == "__main__":
    asyncio.run(main())
