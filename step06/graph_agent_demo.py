# step06/graph_agent_demo.py — 1장: 우리가 그린 에이전트 그래프를 한 칸씩 따라가 본다 (LLM 호출 비용이 든다)
import argparse
import asyncio

from langchain_core.messages import HumanMessage

from app.agent.tools import add_business_days, make_hr_tools, search_rules, today
from app.graph.agent_graph import build_agent_graph
from app.llm import chat_model
from app.prompts import load_prompt

TOOLS = [search_rules, add_business_days, today, *make_hr_tools("E001")[:1]]  # 1장에서는 조회 도구만 (신청 도구는 4장)
graph = build_agent_graph(chat_model, TOOLS, load_prompt("agent", company="에이랩 주식회사"))


async def main(*, values: bool = False) -> None:
    question = "오늘 출장에서 돌아왔으면 출장 보고서는 언제까지 내야 해?"
    print(f"Q. {question}")
    if values:
        async for state in graph.astream({"messages": [HumanMessage(question)]}, stream_mode="values"):
            messages = state["messages"]
            print(f"메시지 {len(messages)}개 — 마지막: {type(messages[-1]).__name__}")
        return

    # stream_mode="updates": 노드 하나가 끝날 때마다 '그 노드가 바꾼 칸'을 받는다
    async for update in graph.astream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, change in update.items():
            for m in change.get("messages", []):
                if getattr(m, "tool_calls", None):
                    print(f"[{node}] 고른 것: {[(c['name'], c['args']) for c in m.tool_calls]}")
                elif node == "tools":
                    print(f"[{node}] 결과: {m.text[:50]}")
            if change.get("answer"):
                print(f"[{node}] 답: {change['answer']['answer']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="그래프의 노드별 실행을 확인합니다.")
    parser.add_argument("--values", action="store_true", help="각 노드가 끝날 때 전체 상태를 표시합니다.")
    asyncio.run(main(values=parser.parse_args().values))
