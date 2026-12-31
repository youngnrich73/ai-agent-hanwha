# step06/self_rag_answer.py — Self-RAG 도전: 검색 서브그래프에 답변 근거 검사를 붙인다
import asyncio
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.graph.self_rag import build_checked_retriever
from app.judge import judge_answer
from app.llm import generate_answer
from app.rag.chain import build_messages, format_docs
from app.schemas import ChatAnswer

MAX_TRIES = 2
QUESTIONS = ["감기로 이틀 쉬면 연차에서 빠져?", "회사 주차장은 몇 대까지 댈 수 있어?"]


class AnswerState(TypedDict):
    question: str
    kept: list[Document]  # 검색 서브그래프와 공유하는 조항 목록
    answer: dict
    grounded: bool
    tries: int


async def generate(state: AnswerState) -> dict:
    messages = build_messages({"question": state["question"], "docs": state["kept"]})
    answer, _ = await generate_answer(messages)
    return {"answer": answer.model_dump(), "tries": state.get("tries", 0) + 1}


async def check(state: AnswerState) -> dict:
    """답변이 검색된 조항에 근거하는지 검사한다."""
    result = await judge_answer(state["question"], format_docs(state["kept"]), state["answer"]["answer"])
    return {"grounded": result.grounded}


def no_answer(state: AnswerState) -> dict:
    answer = ChatAnswer(answer="사내 규정에서 찾을 수 없습니다.", category="기타", found_in_rules=False, sources=[])
    return {"answer": answer.model_dump()}


def after_check(state: AnswerState) -> str:
    return END if state["grounded"] or state["tries"] >= MAX_TRIES else "generate"


def build_answer_graph():
    builder = StateGraph(AnswerState)
    builder.add_node("search", build_checked_retriever())
    builder.add_node("generate", generate)
    builder.add_node("check", check)
    builder.add_node("no_answer", no_answer)
    builder.add_edge(START, "search")
    builder.add_conditional_edges(
        "search", lambda state: "generate" if state["kept"] else "no_answer", ["generate", "no_answer"]
    )
    builder.add_edge("generate", "check")
    builder.add_conditional_edges("check", after_check, ["generate", END])
    builder.add_edge("no_answer", END)
    return builder.compile()


async def main() -> None:
    graph = build_answer_graph()
    for question in QUESTIONS:
        state = await graph.ainvoke({"question": question})
        print(f"Q. {question}\n  답({state.get('tries', 0)}번 만듦): {state['answer']['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
