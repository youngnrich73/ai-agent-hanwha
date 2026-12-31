# app/agent/service.py — STEP 06 업무 도우미의 그래프 실행과 대화 저장
import asyncio
from pathlib import Path
from weakref import WeakValueDictionary

import aiosqlite
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from app.agent.mcp_tools import get_mcp_tools
from app.agent.tools import add_business_days, make_hr_tools, make_web_search, search_rules, today
from app.config import AGENT_MAX_STEPS, CHECKPOINT_DB
from app.graph.agent_graph import build_agent_graph
from app.llm import chat_model
from app.prompts import load_prompt
from app.schemas import ChatAnswer

AGENT_PROMPT = load_prompt("agent", company="에이랩 주식회사")
_checkpointer = None
_checkpoint_lock = asyncio.Lock()
_thread_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


async def get_checkpointer():
    """첫 요청에서 저장소를 열고 서버가 종료될 때까지 공유한다."""
    global _checkpointer
    async with _checkpoint_lock:
        if _checkpointer is None:
            Path(CHECKPOINT_DB).parent.mkdir(parents=True, exist_ok=True)
            _checkpointer = AsyncSqliteSaver(await aiosqlite.connect(CHECKPOINT_DB))
        return _checkpointer


async def close_checkpointer() -> None:
    global _checkpointer
    async with _checkpoint_lock:
        if isinstance(_checkpointer, AsyncSqliteSaver):
            await _checkpointer.conn.close()
        _checkpointer = None


def use_checkpointer(saver) -> None:
    """평가에서 파일을 만들지 않고 메모리 저장소를 사용한다."""
    global _checkpointer
    _checkpointer = saver


async def build_tools(employee_id: str, *, allow_writes: bool = True) -> list:
    """개인 조회와 연차 신청·취소 도구를 해당 직원의 기록에 연결한다."""
    tools = [search_rules, add_business_days, *make_hr_tools(employee_id, allow_writes=allow_writes), *make_web_search()]
    mcp_tools = await get_mcp_tools()
    if mcp_tools:
        tools += mcp_tools  # MCP 시간 서버가 있으면 그 도구가 '오늘'을 알려 준다
    else:
        tools.append(today)
    return tools


async def _build_graph(employee_id: str, *, remember: bool):
    checkpointer = await get_checkpointer() if remember else None
    return build_agent_graph(
        chat_model, await build_tools(employee_id, allow_writes=remember), AGENT_PROMPT,
        checkpointer=checkpointer, summarizer=chat_model if remember else None,
    )


class PendingApprovalError(Exception):
    """현재 대화방의 승인 상태와 요청이 맞지 않는다."""


def _thread_config(employee_id: str, thread_id: str) -> tuple[dict, asyncio.Lock]:
    key = f"{employee_id}:{thread_id}"
    lock = _thread_locks.setdefault(key, asyncio.Lock())
    return {"configurable": {"thread_id": key}, "recursion_limit": AGENT_MAX_STEPS * 2 + 5}, lock


async def run_agent(question: str, employee_id: str, thread_id: str | None, history: list[dict] | None = None) -> dict:
    """대화방이 있으면 서버 기억을 쓰고, history는 빈 대화방에만 넣는다."""
    seed = [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in history or []]
    message = HumanMessage(question)
    if thread_id is None:
        graph = await _build_graph(employee_id, remember=False)
        state = await graph.ainvoke(
            {"messages": [*seed, message], "answer": None}, {"recursion_limit": AGENT_MAX_STEPS * 2 + 5},
        )
        return _result(state)

    config, lock = _thread_config(employee_id, thread_id)
    async with lock:
        graph = await _build_graph(employee_id, remember=True)
        snapshot = await graph.aget_state(config)
        if snapshot.interrupts:
            raise PendingApprovalError("이 대화방에 승인을 기다리는 요청이 있습니다.")
        if snapshot.values:
            seed = []
        state = await graph.ainvoke({"messages": [*seed, message], "answer": None}, config, durability="sync")
        return _result(state)


async def resume_agent(decision: dict, employee_id: str, thread_id: str) -> dict:
    """해당 직원과 대화방에 남은 승인 요청을 이어서 처리한다."""
    config, lock = _thread_config(employee_id, thread_id)
    async with lock:
        graph = await _build_graph(employee_id, remember=True)
        snapshot = await graph.aget_state(config)
        if not snapshot.interrupts:
            raise PendingApprovalError("승인을 기다리는 요청이 없습니다.")
        pending = snapshot.interrupts[0]
        approval_id = decision.get("approval_id")
        if approval_id is not None and approval_id != _approval_id(pending):
            raise PendingApprovalError("이미 처리했거나 다른 승인 요청입니다.")
        command = Command(resume=decision)
        state = await graph.ainvoke(command, config, durability="sync")
        return _result(state)


def _approval_id(interrupt) -> str:
    return f"{interrupt.id}:{interrupt.value['call_id']}"


def _result(state: dict) -> dict:
    messages = state["messages"]
    start = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), 0)
    steps = extract_steps(messages[start:])
    if interrupts := state.get("__interrupt__"):
        pending = interrupts[0]
        return {"answer": None, "pending": {**pending.value, "approval_id": _approval_id(pending)}, "steps": steps}
    return {"answer": ChatAnswer.model_validate(state["answer"]), "pending": None, "steps": steps}


def extract_steps(messages: list) -> list[dict]:
    """메시지 목록에서 '어떤 도구를 어떤 인자로 불러 무엇을 받았나'만 뽑는다."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    steps = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] != "ChatAnswer" and call["id"] in results:  # 답을 만드는 호출은 뺀다
                    result = results[call["id"]]
                    args = result.additional_kwargs.get("approved_args", call["args"])
                    steps.append({"tool": call["name"], "args": args, "result": result.text})
    return steps
