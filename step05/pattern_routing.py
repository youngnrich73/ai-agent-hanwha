# step05/pattern_routing.py — 7장: 라우팅 — 질문을 먼저 분류하고, 정해 둔 길로 보낸다 (LLM 호출 비용이 든다)
import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from app.agent.tools import make_hr_tools, search_rules
from app.llm import chat_model


class Route(BaseModel):
    reason: str = Field(description="분류 이유 한 문장")
    route: Literal["rules", "personal", "chat"] = Field(
        description="rules: 회사 제도 질문, personal: 본인 연차 기록 질문, chat: 인사·잡담·규정과 무관"
    )


router = chat_model.with_structured_output(Route)
QUESTIONS = [
    "출장 보고서는 언제까지 내?",
    "내 연차 몇 개 남았어?",
    "안녕!",
    "내 연차가 며칠 남았고, 내년으로 이월돼?",
]


async def handle(question: str) -> str:
    r = await router.ainvoke([
        {"role": "system", "content": "직원 질문을 세 갈래 중 하나로 분류하세요."},
        {"role": "user", "content": question},
    ])
    if r.route == "rules":  # 정해 둔 길 ① 규정 검색 → 답 (STEP 03·04의 체인)
        context = await search_rules.ainvoke({"query": question})
        reply = await chat_model.ainvoke([
            {"role": "system", "content": "제공된 규정만 근거로 3문장 이내로 답하세요. 근거가 없으면 확인할 수 없다고 안내하세요."},
            {"role": "user", "content": f"질문: {question}\n\n규정 원문:\n{context}"},
        ])
        body = reply.text
    elif r.route == "personal":  # 정해 둔 길 ② 본인 기록 조회 (LLM을 다시 부르지 않는다)
        my_leave, *_ = make_hr_tools("E001")  # 실습용 가상 직원 번호
        body = await my_leave.ainvoke({})
    else:  # 정해 둔 길 ③ 짧은 안내
        body = "사내 규정이나 본인 연차 기록에 대해 물어봐 주세요."
    return f"[{r.route}] {r.reason}\n  → {body}"


async def main() -> None:
    for q in QUESTIONS:
        print(f"Q. {q}\n  {await handle(q)}")


if __name__ == "__main__":
    asyncio.run(main())
