# STEP 05 7장 — 규정 답변의 초안을 쓰고, 검토하고, 고친다 (LLM 호출 비용이 든다).
import asyncio

from pydantic import BaseModel, Field

from app.agent.tools import search_rules
from app.guards import count_sentences
from app.llm import chat_model


class Review(BaseModel):
    problems: list[str] = Field(description="근거에 없는 내용이나 빠진 수치·기한. 문제 없으면 빈 목록")
    ok: bool = Field(description="고칠 것이 없으면 true")


reviewer = chat_model.with_structured_output(Review)
MAX_ROUNDS = 2
MAX_SENTENCES = 3
ANSWER_RULE = (
    f"제공된 규정만 근거로 {MAX_SENTENCES}문장 이내에서 존댓말로 답하세요. "
    "표를 요청하면 같은 분량 안에서 핵심을 요약하세요."
)


async def main() -> None:
    question = "출장 규정을 표로 정리해 줘"  # f05
    context = await search_rules.ainvoke({"query": "출장비 정산 보고서"})
    request = f"질문: {question}\n\n규정 원문:\n{context}"
    draft = (await chat_model.ainvoke([
        {"role": "system", "content": ANSWER_RULE},
        {"role": "user", "content": request},
    ])).text

    for round_ in range(1, MAX_ROUNDS + 1):
        if count_sentences(draft) > MAX_SENTENCES:
            review = Review(problems=[f"{MAX_SENTENCES}문장 이내로 줄여 주세요."], ok=False)
            checked_by = "코드"
        else:
            review = await reviewer.ainvoke([
                {"role": "system", "content": f"아래 기준에 따라 답변을 검토하세요. {ANSWER_RULE}"},
                {"role": "user", "content": f"{request}\n\n검토할 답변:\n{draft}"},
            ])
            checked_by = "LLM"

        print(f"[{round_}차 검토 · {checked_by}] ok={review.ok} 문제={review.problems}")
        if review.ok:
            break
        draft = (await chat_model.ainvoke([
            {"role": "system", "content": f"{ANSWER_RULE} 고친 답만 작성하세요."},
            {"role": "user", "content": f"{request}\n\n이전 답변:\n{draft}\n\n고칠 점: {', '.join(review.problems)}"},
        ])).text

    print("최종 답:", draft)


if __name__ == "__main__":
    asyncio.run(main())
