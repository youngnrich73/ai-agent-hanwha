# STEP 06 4장 — 승인, 수정, 거절을 받아 연차 신청을 처리한다 (LLM 호출 비용이 든다).
import argparse
import asyncio
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.tools import make_hr_tools, today
from app.config import HR_DB_PATH
from app.graph.agent_graph import build_agent_graph
from app.llm import chat_model
from app.prompts import load_prompt

EMPLOYEE_ID = "E001"


def next_monday() -> date:
    start = date.today() + timedelta(days=14)
    return start + timedelta(days=(7 - start.weekday()) % 7)


def make_graph():
    return build_agent_graph(
        chat_model,
        [today, *make_hr_tools(EMPLOYEE_ID, allow_writes=True)],
        load_prompt("agent", company="에이랩 주식회사"),
        checkpointer=InMemorySaver(),
    )


def ask_human(pending: dict, *, allow_edit: bool = True) -> dict:
    """신청 예정 내용을 보여 주고 직원의 결정을 받는다."""
    print(f"\n⏸ 승인 요청: {pending['tool']} {pending['args']}")
    if pending.get("note"):
        print(f"   참고: {pending['note']}")
    can_edit_days = allow_edit and pending["tool"] == "submit_leave_request"
    prompt = "   승인(a) / 수정(e) / 거절(r)? " if can_edit_days else "   승인(a) / 거절(r)? "
    while True:
        choice = input(prompt).strip().lower()
        if choice == "a":
            return {"type": "approve"}
        if choice == "r":
            return {"type": "reject", "reason": input("   거절 사유: ")}
        if choice == "e" and can_edit_days:
            try:
                days = float(input("   며칠로 바꿀까요? "))
            except ValueError:
                days = 0
            if isfinite(days) and days > 0 and days % 0.5 == 0:
                return {"type": "edit", "args": {"days": days}}
            print("   0.5일 단위의 양수를 입력해 주세요.")


def request_rows() -> list[tuple]:
    path = Path(HR_DB_PATH).resolve()
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            return conn.execute(
                "SELECT request_id, start_date, days, status FROM leave_requests WHERE employee_id = ? ORDER BY request_id",
                (EMPLOYEE_ID,),
            ).fetchall()
    except sqlite3.OperationalError as error:
        if str(error) in {"no such table: leave_requests", "unable to open database file"}:
            raise SystemExit("실습 DB를 먼저 준비해 주세요. uv run python -m step06.add_requests_table") from error
        raise


async def ask(graph, config: dict, question: str, *, allow_edit: bool = True) -> None:
    print(f"\nQ. {question}")
    state = await graph.ainvoke({"messages": [HumanMessage(question)]}, config)
    while state.get("__interrupt__"):
        pending = state["__interrupt__"][0].value
        decision = ask_human(pending, allow_edit=allow_edit)
        state = await graph.ainvoke(Command(resume=decision), config)
    print(f"\nA. {state['answer']['answer']}")
    print(f"DB의 신청 기록: {request_rows()}")


async def main(*, tomorrow: bool = False) -> None:
    request_rows()  # 모델을 부르기 전에 실습 DB를 확인한다.
    start = date.today() + timedelta(days=1) if tomorrow else next_monday()
    config = {"configurable": {"thread_id": "hitl-demo"}}
    await ask(make_graph(), config, f"{start}부터 연차 2일 신청해 줘. 사유는 가족 여행이야.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="연차 신청의 승인 절차를 실습합니다.")
    parser.add_argument("--tomorrow", action="store_true", help="내일 날짜로 신청해 3일 전 규칙을 확인합니다.")
    asyncio.run(main(tomorrow=parser.parse_args().tomorrow))
