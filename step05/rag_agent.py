# step05/rag_agent.py — 4장: 내 RAG를 도구로 쓰는 에이전트 (LLM 호출 비용이 든다)
import asyncio
import time

from langchain.agents import create_agent

from app.agent.service import extract_steps
from app.agent.simple_agent import SimpleAgent
from app.agent.tools import add_business_days, search_rules, today
from app.config import AGENT_MAX_STEPS
from app.llm import chat_model
from app.prompts import load_prompt
from app.rag.rewrite import condense_question
from app.schemas import ChatAnswer

TOOLS = [search_rules, today, add_business_days]
SYSTEM = load_prompt("agent", company="에이랩 주식회사")
QUESTIONS = [
    "안녕하세요",
    "할머니가 돌아가시면 휴가 며칠 받아?",  # d10
    "다음 달에 부산 출장이 있는데 노트북을 가져가야 하고 출장비도 궁금하고 다녀와서 보고서는 언제 내는지도 알려줘",  # f03
]
EXERCISE_QUESTIONS = ["회사 주차장은 몇 대까지 댈 수 있어?", "제53조가 무슨 내용이야?"]
HISTORY = [
    {"role": "user", "content": "연차는 며칠 전에 신청해야 해?"},
    {"role": "assistant", "content": "연차는 사용 예정일 3일 전까지 전자결재로 부서장의 승인을 받아야 합니다. (제26조)"},
]


async def main() -> None:
    agent = create_agent(chat_model, TOOLS, system_prompt=SYSTEM, response_format=ChatAnswer)
    simple = SimpleAgent(chat_model, TOOLS, SYSTEM, max_steps=AGENT_MAX_STEPS)

    for question in [*QUESTIONS, *EXERCISE_QUESTIONS]:
        start = time.perf_counter()
        state = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
        elapsed = time.perf_counter() - start
        answer: ChatAnswer = state["structured_response"]
        steps = extract_steps(state["messages"])
        print(f"\nQ. {question}  (create_agent 도구 {len(steps)}회, {elapsed:.1f}초)")
        for s in steps:
            first = s["result"].splitlines()[0][:40] if s["result"] else ""
            print(f"  {s['tool']}({s['args']}) → {first} …")
        print(f"  답: {answer.answer}")
        print(f"  근거: {answer.sources}")
        if question in QUESTIONS:
            start = time.perf_counter()
            result = await simple.run(question)
            print(f"  SimpleAgent 도구 {len(result.steps)}회, {time.perf_counter() - start:.1f}초")

    follow_up = "그럼 반차는 어떻게 신청해?"
    state = await agent.ainvoke({"messages": [*HISTORY, {"role": "user", "content": follow_up}]})
    queries = [step["args"]["query"] for step in extract_steps(state["messages"]) if step["tool"] == "search_rules"]
    print(f"\nQ. {follow_up}")
    print(f"  에이전트 검색어: {queries}")
    print(f"  독립 질문: {await condense_question(HISTORY, follow_up)}")
    print(f"  답: {state['structured_response'].answer}")


if __name__ == "__main__":
    asyncio.run(main())
