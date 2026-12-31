# STEP 06 4장 — LLM 없이 interrupt와 Command(resume=...)를 확인한다.
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class SendState(TypedDict):
    draft: str
    result: str


def review(state: SendState) -> dict:
    print("  [review 노드 실행]")
    decision = interrupt({"draft": state["draft"]})
    print(f"  [review 노드: 사람의 답 = {decision}]")
    return {"result": "보냈다" if decision == "ok" else "보내지 않았다"}


def main() -> None:
    builder = StateGraph(SendState)
    builder.add_node("review", review)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "mail-1"}}

    print("1) 처음 실행")
    state = graph.invoke({"draft": "내일 회의는 10시입니다", "result": ""}, config)
    print("   돌려받은 것:", state["__interrupt__"][0].value)
    print("   다음 노드:", graph.get_state(config).next)

    print("2) 사람이 'ok'라고 답하고 이어서 실행")
    state = graph.invoke(Command(resume="ok"), config)
    print("   결과:", state["result"])


if __name__ == "__main__":
    main()
