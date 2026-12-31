# STEP 06 4장 — 같은 대화방에서 신청한 연차의 취소를 승인한다 (LLM 호출 비용이 든다).
import asyncio

from step06.hitl_demo import ask, make_graph, next_monday, request_rows


async def main() -> None:
    request_rows()
    graph = make_graph()
    config = {"configurable": {"thread_id": "cancel-demo"}}
    await ask(graph, config, f"{next_monday()}부터 연차 1일 신청해 줘. 사유는 개인 일정이야.", allow_edit=False)
    await ask(graph, config, "방금 신청한 거 취소해 줘.", allow_edit=False)


if __name__ == "__main__":
    asyncio.run(main())
