# tests/test_graph.py — STEP 06 그래프를 가짜 LLM으로 확인한다
import asyncio
import sqlite3
from contextlib import closing
from datetime import date, timedelta

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent import tools as agent_tools
from app.agent.tools import add_business_days, make_hr_tools
from app.graph.agent_graph import build_agent_graph
from app.graph.self_rag import build_checked_retriever
from step06.add_requests_table import prepare_requests_table
from tests.test_agent import ANSWER, ScriptedModel, call


CFG = {"configurable": {"thread_id": "t1"}}


def test_graph_runs_same_script_as_simple_agent():
    model = ScriptedModel(messages=iter([
        call("add_business_days", {"start": "2026-12-04", "days": 5}, "c1"),
        call("ChatAnswer", ANSWER, "c2"),
    ]))
    graph = build_agent_graph(model, [add_business_days], "테스트")
    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("5영업일 뒤는?")]}))

    assert state["answer"]["answer"] == "12월 11일까지입니다."
    assert state["messages"][2].content == "2026-12-11 (금요일)"
    assert state["messages"][-1].tool_call_id == "c2"


def test_tool_error_becomes_observation():
    model = ScriptedModel(messages=iter([
        call("delete_all", {}, "c1"),
        call("add_business_days", {"start": "12월 4일", "days": 5}, "c2"),
        call("ChatAnswer", ANSWER, "c3"),
    ]))
    graph = build_agent_graph(model, [add_business_days], "테스트")
    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("?")]}))

    tool_texts = [message.content for message in state["messages"] if message.type == "tool"]
    assert "delete_all" in tool_texts[0]
    assert "형식" in tool_texts[1]
    assert state["answer"] is not None

# tests/test_graph.py — 파일 끝에 추가
class FakeSearch:
    """질문에 '병가'가 있을 때만 조항을 찾는 가짜 검색기"""

    def __init__(self):
        self.queries = []

    async def ainvoke(self, query):
        from langchain_core.documents import Document

        self.queries.append(query)
        return [Document("제29조 (병가) …")] if "병가" in query else [Document("제70조 (포상) …")]


async def fake_grade(question, doc):
    return "병가" in doc.page_content


async def fake_rewrite(question):
    return "질병으로 인한 병가 연차 차감"


def test_checked_retriever_rewrites_once():
    search = FakeSearch()
    rag = build_checked_retriever(search=search, grade=fake_grade, rewrite=fake_rewrite, max_retries=1)
    state = asyncio.run(rag.ainvoke({"question": "감기로 이틀 쉬면 연차에서 빠져?"}))
    assert state["attempts"] == 2 and [d.page_content for d in state["kept"]] == ["제29조 (병가) …"]
    assert state["tried"] == ["감기로 이틀 쉬면 연차에서 빠져?", "질병으로 인한 병가 연차 차감"]


def test_checked_retriever_gives_up():
    async def never(question, doc):
        return False

    rag = build_checked_retriever(search=FakeSearch(), grade=never, rewrite=fake_rewrite, max_retries=1)
    state = asyncio.run(rag.ainvoke({"question": "회사 주차장은 몇 대?"}))
    assert state["attempts"] == 2 and state["kept"] == []  # 한 번만 다시 찾고 멈춘다


def test_checked_retriever_stops_before_repeating_query():
    async def reject_all(question, doc):
        return False

    search = FakeSearch()
    rag = build_checked_retriever(search=search, grade=reject_all, rewrite=fake_rewrite, max_retries=3)
    question = "회사 주차장은 몇 대?"
    state = asyncio.run(rag.ainvoke({"question": question}))

    assert state["attempts"] == 2
    assert state["tried"] == search.queries == [question, "질병으로 인한 병가 연차 차감"]
    assert state["kept"] == []


def test_memory_keeps_thread():
    model = ScriptedModel(messages=iter([call("ChatAnswer", ANSWER, f"c{i}") for i in range(3)]))
    graph = build_agent_graph(model, [add_business_days], "테스트", checkpointer=InMemorySaver())

    asyncio.run(graph.ainvoke({"messages": [HumanMessage("첫 질문")]}, CFG))
    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("두 번째 질문")]}, CFG))
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["첫 질문", "두 번째 질문"]

    other_config = {"configurable": {"thread_id": "t2"}}
    other = asyncio.run(graph.ainvoke({"messages": [HumanMessage("다른 방")]}, other_config))
    assert [m.content for m in other["messages"] if isinstance(m, HumanMessage)] == ["다른 방"]


def test_long_conversation_is_summarized(monkeypatch):
    from app.graph import agent_graph

    monkeypatch.setattr(agent_graph, "MEMORY_KEEP_TURNS", 2)
    model = ScriptedModel(messages=iter([call("ChatAnswer", ANSWER, f"c{i}") for i in range(3)]))
    summary = "직원이 출장 보고서 기한(5영업일)을 물었다."
    summarizer = GenericFakeChatModel(messages=iter([AIMessage(summary)]))
    graph = build_agent_graph(model, [add_business_days], "테스트", checkpointer=InMemorySaver(), summarizer=summarizer)

    for question in ["질문1", "질문2", "질문3"]:
        state = asyncio.run(graph.ainvoke({"messages": [HumanMessage(question)]}, CFG))
    assert [m.content for m in state["messages"] if isinstance(m, HumanMessage)] == ["질문2", "질문3"]
    assert state["summary"] == summary
    snapshot = asyncio.run(graph.aget_state(CFG))
    assert snapshot.values["summary"] == summary


def next_monday() -> str:
    day = date.today() + timedelta(days=14)
    return (day + timedelta(days=(7 - day.weekday()) % 7)).isoformat()


@pytest.fixture
def hr_db(tmp_path, monkeypatch):
    db = tmp_path / "hr.db"
    year = date.today().year
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE employees (employee_id TEXT, name TEXT, dept TEXT, join_date TEXT);
            CREATE TABLE leave_grant (employee_id TEXT, year INTEGER, days REAL);
            CREATE TABLE leave_usage (employee_id TEXT, use_date TEXT, kind TEXT, days REAL);
            INSERT INTO employees VALUES ('E001', '가', '개발', '2020-01-01');
            INSERT INTO employees VALUES ('E002', '나', '영업', '2021-01-01');
        """)
        conn.executemany("INSERT INTO leave_grant VALUES ('E001', ?, 15)", [(year,), (year + 1,)])
        conn.execute("INSERT INTO leave_usage VALUES ('E001', ?, '연차', 2)", (f"{year}-01-02",))
    prepare_requests_table(db)
    monkeypatch.setattr(agent_tools, "HR_DB_PATH", str(db))
    return db


def requests_in(db) -> list[tuple]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT employee_id, start_date, days, status FROM leave_requests ORDER BY request_id").fetchall()


def test_risky_tool_waits_for_approval(hr_db):
    start = next_monday()
    args = {"start": start, "days": 2, "reason": "가족 행사"}
    model = ScriptedModel(messages=iter([call("submit_leave_request", args, "c1"), call("ChatAnswer", ANSWER, "c2")]))
    graph = build_agent_graph(model, make_hr_tools("E001", allow_writes=True), "테스트", checkpointer=InMemorySaver())

    state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("연차 신청해 줘")]}, CFG))
    pending = state["__interrupt__"][0].value
    assert pending["tool"] == "submit_leave_request" and pending["args"] == args
    assert "남은 일수" in pending["note"]
    assert requests_in(hr_db) == []

    state = asyncio.run(graph.ainvoke(Command(resume={"type": "approve"}), CFG))
    assert requests_in(hr_db) == [("E001", start, 2.0, "신청")]
    assert "신청 완료" in state["messages"][-3].content


@pytest.mark.parametrize(("decision", "expected_days"), [
    ({"type": "edit", "args": {"days": 1}}, 1.0),
    ({"type": "reject", "reason": "날짜를 다시 정한다"}, None),
])
def test_edit_and_reject(hr_db, decision, expected_days):
    start = next_monday()
    args = {"start": start, "days": 2, "reason": "휴식"}
    model = ScriptedModel(messages=iter([call("submit_leave_request", args, "c1"), call("ChatAnswer", ANSWER, "c2")]))
    graph = build_agent_graph(model, make_hr_tools("E001", allow_writes=True), "테스트", checkpointer=InMemorySaver())
    asyncio.run(graph.ainvoke({"messages": [HumanMessage("신청해 줘")]}, CFG))
    state = asyncio.run(graph.ainvoke(Command(resume=decision), CFG))
    if expected_days is None:
        assert "거절" in state["messages"][-3].content
        assert requests_in(hr_db) == []
    else:
        assert requests_in(hr_db) == [("E001", start, expected_days, "신청")]


def test_submit_tool_checks_rules(hr_db):
    submit = make_hr_tools("E001", allow_writes=True)[1]
    soon = (date.today() + timedelta(days=1)).isoformat()
    later = next_monday()
    saturday = (date.fromisoformat(later) - timedelta(days=2)).isoformat()
    assert "3일 전" in submit.invoke({"start": soon, "days": 1, "reason": "실습"})
    assert "남은 연차" in submit.invoke({"start": later, "days": 30, "reason": "실습"})
    assert "0.5 단위" in submit.invoke({"start": later, "days": 0.3, "reason": "실습"})
    assert "주말" in submit.invoke({"start": saturday, "days": 1, "reason": "실습"})
    assert list(submit.tool_call_schema.model_fields) == ["start", "days", "reason"]
    assert requests_in(hr_db) == []


def test_multiple_approvals_write_each_request_once(hr_db):
    start = next_monday()
    args = {"start": start, "days": 2, "reason": "휴식"}
    calls = AIMessage("", tool_calls=[
        *call("submit_leave_request", args, "c1").tool_calls,
        *call("my_leave", {}, "c2").tool_calls,
        *call("submit_leave_request", {**args, "days": 1}, "c3").tool_calls,
    ])
    model = ScriptedModel(messages=iter([calls, call("ChatAnswer", ANSWER, "c4")]))
    graph = build_agent_graph(model, make_hr_tools("E001", allow_writes=True), "테스트", checkpointer=InMemorySaver())
    asyncio.run(graph.ainvoke({"messages": [HumanMessage("연차 신청 두 건을 넣어 줘")]}, CFG))
    state = asyncio.run(graph.ainvoke(Command(resume={"type": "approve"}), CFG))
    assert state["__interrupt__"][0].value["args"]["days"] == 1
    assert requests_in(hr_db) == []

    state = asyncio.run(graph.ainvoke(Command(resume={"type": "approve"}), CFG))
    assert [message.tool_call_id for message in state["messages"] if message.type == "tool"] == ["c1", "c2", "c3", "c4"]
    assert requests_in(hr_db) == [("E001", start, 2.0, "신청"), ("E001", start, 1.0, "신청")]


def test_cancellation_needs_approval_and_checks_owner(hr_db):
    start = next_monday()
    submit = make_hr_tools("E001", allow_writes=True)[1]
    assert "신청 완료" in submit.invoke({"start": start, "days": 1, "reason": "실습"})

    for employee_id in ("E002", "E001"):
        model = ScriptedModel(messages=iter([
            call("cancel_leave_request", {"request_id": 1}, "c1"), call("ChatAnswer", ANSWER, "c2"),
        ]))
        graph = build_agent_graph(model, make_hr_tools(employee_id, allow_writes=True), "테스트", checkpointer=InMemorySaver())
        state = asyncio.run(graph.ainvoke({"messages": [HumanMessage("신청 1번 취소해 줘")]}, CFG))
        assert state["__interrupt__"][0].value["tool"] == "cancel_leave_request"
        assert requests_in(hr_db) == [("E001", start, 1.0, "신청")]
        result = asyncio.run(graph.ainvoke(Command(resume={"type": "approve"}), CFG))
        if employee_id == "E002":
            assert "없습니다" in result["messages"][-3].content
    assert requests_in(hr_db) == [("E001", start, 1.0, "취소")]


def test_write_tools_require_checkpointer():
    model = ScriptedModel(messages=iter([]))
    with pytest.raises(ValueError, match="체크포인터"):
        build_agent_graph(model, make_hr_tools("E001", allow_writes=True), "테스트")


def test_requests_migration_preserves_existing_grants(hr_db):
    count, next_year = prepare_requests_table(hr_db)
    assert count == 0
    with closing(sqlite3.connect(hr_db)) as conn:
        grants = conn.execute("SELECT employee_id, days FROM leave_grant WHERE year = ? ORDER BY employee_id", (next_year,)).fetchall()
    assert grants == [("E001", 15), ("E002", 19)]


def test_graph_shape():
    model = ScriptedModel(messages=iter([]))
    graph = build_agent_graph(
        model, make_hr_tools("E001", allow_writes=True), "테스트",
        checkpointer=InMemorySaver(), summarizer=model,
    )
    assert set(graph.get_graph().nodes) == {
        "__start__", "__end__", "model", "tools", "approve", "answer", "summarize",
    }


@pytest.mark.parametrize(("decision", "days"), [
    ({"type": "approve"}, 2.0),
    ({"type": "edit", "args": {"days": 1.5}}, 1.5),
    ({"type": "reject", "reason": "일정을 다시 정한다"}, None),
])
def test_api_resumes_after_restart(hr_db, tmp_path, monkeypatch, decision, days):
    from fastapi.testclient import TestClient

    from app.agent import service
    from app.main import app

    path = tmp_path / "checkpoints.db"
    start = next_monday()
    model = ScriptedModel(messages=iter([
        call("submit_leave_request", {"start": start, "days": 2, "reason": "병원"}, "c1"),
        call("ChatAnswer", ANSWER, "c2"),
    ]))

    async def fake_tools(employee_id, *, allow_writes=True):
        return make_hr_tools(employee_id, allow_writes=allow_writes)

    monkeypatch.setattr(service, "CHECKPOINT_DB", str(path))
    monkeypatch.setattr(service, "chat_model", model)
    monkeypatch.setattr(service, "build_tools", fake_tools)
    room = {"employee_id": "E001", "thread_id": "승인-테스트"}
    ask = {"question": "연차 신청해 줘", **room}
    with TestClient(app) as client:
        paused = client.post("/agent", json=ask)
        assert paused.status_code == 200
        data = paused.json()
        assert data["answer"] is None
        assert data["pending"]["tool"] == "submit_leave_request"
        assert requests_in(hr_db) == []
        assert client.post("/agent", json=ask).status_code == 409
    assert path.is_file()

    with TestClient(app) as client:
        payload = {**room, **decision, "approval_id": data["pending"]["approval_id"]}
        assert client.post("/agent/resume", json={**payload, "employee_id": "E002"}).status_code == 409
        assert client.post("/agent/resume", json={**payload, "approval_id": "old"}).status_code == 409
        resumed = client.post("/agent/resume", json=payload)
        assert resumed.status_code == 200
        result = resumed.json()
        assert result["pending"] is None
        assert result["answer"] == ANSWER["answer"]
        assert result["steps"][0]["args"]["days"] == (days if days is not None else 2)
        assert requests_in(hr_db) == ([] if days is None else [("E001", start, days, "신청")])
        assert client.post("/agent/resume", json=payload).status_code == 409
        assert client.post("/agent/resume", json={**payload, "type": "모두 승인"}).status_code == 422


def test_service_isolates_employee_and_keeps_thread(tmp_path, monkeypatch):
    from app.agent import service

    seen = []

    class RecordingModel:
        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages):
            seen.append([message.text for message in messages if isinstance(message, HumanMessage)])
            return AIMessage("답변입니다.")

    async def fake_tools(employee_id, *, allow_writes=True):
        return []

    monkeypatch.setattr(service, "CHECKPOINT_DB", str(tmp_path / "checkpoints.db"))
    monkeypatch.setattr(service, "chat_model", RecordingModel())
    monkeypatch.setattr(service, "build_tools", fake_tools)

    async def exercise():
        try:
            await service.run_agent("첫 질문", "E001", "같은-방")
            await service.close_checkpointer()
            await service.run_agent("두 번째 질문", "E001", "같은-방")
            await service.run_agent("다른 직원", "E002", "같은-방")
        finally:
            await service.close_checkpointer()

    asyncio.run(exercise())
    assert seen == [["첫 질문"], ["첫 질문", "두 번째 질문"], ["다른 직원"]]


def test_old_approval_id_does_not_approve_next_request(hr_db, tmp_path, monkeypatch):
    from app.agent import service

    args = {"start": next_monday(), "days": 1, "reason": "휴식"}
    proposals = AIMessage("", tool_calls=[
        *call("submit_leave_request", args, "first").tool_calls,
        *call("submit_leave_request", {**args, "days": 2}, "second").tool_calls,
    ])
    model = ScriptedModel(messages=iter([proposals, call("ChatAnswer", ANSWER, "answer")]))

    async def fake_tools(employee_id, *, allow_writes=True):
        return make_hr_tools(employee_id, allow_writes=allow_writes)

    monkeypatch.setattr(service, "CHECKPOINT_DB", str(tmp_path / "checkpoints.db"))
    monkeypatch.setattr(service, "chat_model", model)
    monkeypatch.setattr(service, "build_tools", fake_tools)

    async def exercise():
        try:
            first = await service.run_agent("연차 두 건을 신청해 줘", "E001", "t1")
            decision = {"type": "approve", "approval_id": first["pending"]["approval_id"]}
            second = await service.resume_agent(decision, "E001", "t1")
            assert second["pending"]["approval_id"] != decision["approval_id"]
            with pytest.raises(service.PendingApprovalError):
                await service.resume_agent(decision, "E001", "t1")
            assert requests_in(hr_db) == []
            await service.resume_agent({"type": "reject", "approval_id": second["pending"]["approval_id"]}, "E001", "t1")
        finally:
            await service.close_checkpointer()

    asyncio.run(exercise())
    assert requests_in(hr_db) == [("E001", args["start"], 1.0, "신청")]


def test_grade_hitl():
    from evals.agent_eval import grade_hitl

    case = {"expected_interrupt": "submit_leave_request", "expected_request_days": 2}
    assert grade_hitl(case, ["submit_leave_request"], 2) == []
    assert len(grade_hitl(case, [], 0)) == 2
    assert grade_hitl(case, ["submit_leave_request", "submit_leave_request"], 2)
    assert grade_hitl({"expected_interrupt": None}, ["submit_leave_request"], 0)
    assert grade_hitl({}, ["아무거나"], 9) == []
