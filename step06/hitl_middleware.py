# STEP 06 4장 — create_agent의 승인 미들웨어를 확인한다 (LLM 호출 비용이 든다).
import argparse
import asyncio

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.tools import make_hr_tools, today
from app.llm import chat_model
from app.prompts import load_prompt
from step06.hitl_demo import EMPLOYEE_ID, next_monday


async def main(*, approve_or_reject: bool = False) -> None:
    submit_review = True
    if approve_or_reject:
        submit_review = {
            "allowed_decisions": ["approve", "reject"],
            "description": "연차 신청은 직원 본인의 확인이 필요합니다.",
        }
    agent = create_agent(
        chat_model,
        [today, *make_hr_tools(EMPLOYEE_ID, allow_writes=True)],
        system_prompt=load_prompt("agent", company="에이랩 주식회사"),
        middleware=[HumanInTheLoopMiddleware(interrupt_on={
            "submit_leave_request": submit_review,
            "cancel_leave_request": True,
        })],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "mw-demo"}, "recursion_limit": 20}
    question = f"{next_monday()}부터 연차 1일 신청해 줘. 사유는 개인 일정이야."
    state = await agent.ainvoke({"messages": [{"role": "user", "content": question}]}, config)
    while state.get("__interrupt__"):
        pending = state["__interrupt__"][0].value
        actions = pending["action_requests"]
        print("[action_requests] 승인이 필요한 호출")
        for action in actions:
            print(f"  - {action['name']} {action['args']}")
            print(f"    설명: {action['description'].splitlines()[0]}")
        print("[review_configs] 호출마다 허용되는 결정")
        for review in pending["review_configs"]:
            print(f"  - {review['action_name']} → {review['allowed_decisions']}")
        decisions = [{"type": "reject", "message": "실습에서는 신청을 진행하지 않습니다."} for _ in actions]
        state = await agent.ainvoke(Command(resume={"decisions": decisions}), config)
    print("답:", state["messages"][-1].text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="create_agent의 승인 미들웨어를 실습합니다.")
    parser.add_argument("--approve-or-reject", action="store_true", help="미들웨어의 수정 선택지를 숨깁니다.")
    asyncio.run(main(approve_or_reject=parser.parse_args().approve_or_reject))
