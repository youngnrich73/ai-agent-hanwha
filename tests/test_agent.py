# tests/test_agent.py — 에이전트 루프와 도구를 LLM 없이 확인한다 (LLM을 부르지 않는다)
import asyncio
import sqlite3
from contextlib import closing
from datetime import date
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from app.agent import tools as agent_tools
from app.agent.service import extract_steps
from app.agent.simple_agent import SimpleAgent
from app.agent.tools import Checklist, Todo, add_business_days, make_hr_tools, make_web_search, rule_checklist


class ScriptedModel(GenericFakeChatModel):
    """정해 둔 응답을 차례로 돌려주는 가짜 LLM. 진짜 LLM처럼 도구를 붙일 수 있게 bind_tools만 더했다."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, args: dict, id_: str) -> AIMessage:
    """LLM이 도구를 부르는 응답을 흉내 낸다"""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id_, "type": "tool_call"}])


ANSWER = {"answer": "12월 11일까지입니다.", "category": "출장", "found_in_rules": False, "sources": []}


def test_add_business_days_skips_weekend():
    assert add_business_days.invoke({"start": "2026-12-04", "days": 5}) == "2026-12-11 (금요일)"  # 금 → 다음 주 금
    assert add_business_days.invoke({"start": "2026-12-05", "days": 1}) == "2026-12-07 (월요일)"  # 토 → 월
    assert add_business_days.invoke({"start": "2027-03-12", "days": 1}) == "2027-03-16 (화요일)"  # 3/15 창립기념일(월) 제외
    assert "형식" in add_business_days.invoke({"start": "12월 4일", "days": 5})


def test_agent_calls_tool_then_answers():
    model = ScriptedModel(messages=iter([call("add_business_days", {"start": "2026-12-04", "days": 5}, "c1"),
                                         call("ChatAnswer", ANSWER, "c2")]))
    result = asyncio.run(SimpleAgent(model, [add_business_days], "테스트").run("5영업일 뒤는?"))
    assert [s.tool for s in result.steps] == ["add_business_days"]
    assert result.steps[0].result == "2026-12-11 (금요일)"
    assert result.answer.answer == "12월 11일까지입니다." and result.stopped == "done"
    assert result.llm_calls == 2


def test_agent_reports_unknown_tool_and_keeps_going():
    model = ScriptedModel(messages=iter([call("delete_all", {}, "c1"), call("ChatAnswer", ANSWER, "c2")]))
    result = asyncio.run(SimpleAgent(model, [add_business_days], "테스트").run("지워 줘"))
    assert result.steps[0].result.startswith("오류")  # 멈추지 않고 오류를 관찰로 돌려준다
    assert result.answer is not None


def test_agent_survives_tool_exception():
    @tool
    def broken() -> str:
        """항상 실패하는 테스트 도구."""
        raise RuntimeError("DB 연결 실패")

    model = ScriptedModel(messages=iter([call("broken", {}, "c1"), call("ChatAnswer", ANSWER, "c2")]))
    result = asyncio.run(SimpleAgent(model, [broken], "테스트").run("?"))
    assert result.steps[0].result == "오류: RuntimeError: DB 연결 실패"
    assert result.stopped == "done"
    assert result.answer is not None


def test_agent_stops_at_max_steps():
    # 매번 인자가 다른 호출 — 같은 호출 반복(7절 도전)에 걸리지 않고 상한까지 간다
    loop = iter([call("add_business_days", {"start": "2026-12-04", "days": i + 1}, f"c{i}") for i in range(10)])
    result = asyncio.run(SimpleAgent(ScriptedModel(messages=loop), [add_business_days], "테스트", max_steps=3).run("?"))
    assert result.stopped == "max_steps" and len(result.steps) == 3 and result.answer is None


def test_agent_stops_on_repeated_call():
    model = ScriptedModel(messages=iter([
        call("add_business_days", {"start": "2026-12-04", "days": 1}, "c1"),
        call("add_business_days", {"days": 1, "start": "2026-12-04"}, "c2"),
    ]))
    result = asyncio.run(SimpleAgent(model, [add_business_days], "테스트").run("?"))
    assert result.stopped == "repeated"
    assert len(result.steps) == 1
    assert result.answer is None
    assert result.llm_calls == 2


def test_my_leave_reads_only_own_record(tmp_path, monkeypatch):
    db = tmp_path / "hr #실습.db"
    year = date.today().year
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE employees (employee_id TEXT, name TEXT, dept TEXT, join_date TEXT);
            CREATE TABLE leave_grant (employee_id TEXT, year INTEGER, days REAL);
            CREATE TABLE leave_usage (employee_id TEXT, use_date TEXT, kind TEXT, days REAL);
            INSERT INTO employees VALUES ('E001', '김하나', '개발', '2020-01-01');
            INSERT INTO employees VALUES ('E002', '박두리', '영업', '2021-01-01');
        """)
        conn.executemany("INSERT INTO leave_grant VALUES (?, ?, ?)", [
            ("E001", year, 15), ("E001", year - 1, 10), ("E002", year, 20),
        ])
        conn.executemany("INSERT INTO leave_usage VALUES (?, ?, ?, ?)", [
            ("E001", f"{year}-03-02", "연차", 2),
            ("E001", f"{year - 1}-03-02", "연차", 5),
            ("E002", f"{year}-03-02", "연차", 8),
        ])

    monkeypatch.setattr(agent_tools, "HR_DB_PATH", str(db))
    my_leave = make_hr_tools("E001")[0]
    assert list(my_leave.tool_call_schema.model_fields) == []
    text = my_leave.invoke({})
    assert "김하나" in text and "부여 15일" in text and "남은 일수 13일" in text
    assert my_leave.invoke({"employee_id": "E002"}) == text
    assert "박두리" in make_hr_tools("E002")[0].invoke({})
    assert "직원 기록을 찾지 못했습니다" in make_hr_tools("E999")[0].invoke({})


def test_draft_leave_request_uses_fixed_employee(tmp_path, monkeypatch):
    db = tmp_path / "hr.db"
    monkeypatch.setattr(agent_tools, "HR_DB_PATH", str(db))
    draft = make_hr_tools("E001")[1]
    assert set(draft.tool_call_schema.model_fields) == {"start", "days", "reason"}
    args = {"start": "2026-12-24", "days": 1.5, "reason": "개인 일정"}
    result = draft.invoke({**args, "employee_id": "E002"})
    assert "E001" in result and "E002" not in result
    assert "2026-12-24" in result and "1.5일" in result and "개인 일정" in result
    assert "전자결재에서 직접 신청" in result
    assert "0.5일 단위" in draft.invoke({**args, "days": 0.75})
    assert "YYYY-MM-DD" in draft.invoke({**args, "start": "2026-02-30"})
    assert not db.exists()


def test_web_search_is_optional(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert make_web_search() == []
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    search, = make_web_search()
    assert search.name == "web_search" and search.max_results == 3


def test_rule_checklist_formats_tasks_from_search(monkeypatch):
    topic = "출장 다녀와서 할 일"
    rules = "제42조 출장 종료 후 7일 이내에 정산 신청\n제43조 복귀 후 5영업일 이내에 출장 보고서 제출"

    def retrieve(query):
        assert query == topic
        return [Document(page_content=rules)]

    async def extract(messages):
        assert rules in messages[-1]["content"]
        return Checklist(todos=[
            Todo(item="출장비 정산", deadline="7일", article="제42조"),
            Todo(item="출장 보고서 제출", deadline="5영업일", article="제43조"),
        ])

    monkeypatch.setattr(agent_tools, "_retriever", RunnableLambda(retrieve))
    monkeypatch.setattr(agent_tools, "checklist_model", SimpleNamespace(ainvoke=extract))
    result = asyncio.run(rule_checklist.ainvoke({"topic": topic}))
    assert result.splitlines() == [
        "- 출장비 정산 (기한: 7일, 제42조)",
        "- 출장 보고서 제출 (기한: 5영업일, 제43조)",
    ]


def test_rule_checklist_skips_model_when_search_finds_nothing(monkeypatch):
    monkeypatch.setattr(agent_tools, "_retriever", RunnableLambda(lambda _: []))
    monkeypatch.setattr(agent_tools, "checklist_model", None)
    result = asyncio.run(rule_checklist.ainvoke({"topic": "해당 조항이 없는 질문"}))
    assert "해당하는 규정을 찾지 못했습니다" in result


def test_extract_steps_pairs_calls_with_results():
    messages = [
        call("search_rules", {"query": "경조 휴가"}, "c1"),
        ToolMessage("제27조 (경조 휴가)", tool_call_id="c1"),
        call("ChatAnswer", ANSWER, "c2"),
        ToolMessage("Returning structured response", tool_call_id="c2"),
    ]
    assert extract_steps(messages) == [
        {"tool": "search_rules", "args": {"query": "경조 휴가"}, "result": "제27조 (경조 휴가)"}
    ]


def test_create_agent_runs_same_script():
    from langchain.agents import create_agent

    from app.schemas import ChatAnswer

    model = ScriptedModel(messages=iter([
        call("add_business_days", {"start": "2026-12-04", "days": 5}, "c1"),
        call("ChatAnswer", ANSWER, "c2"),
    ]))
    agent = create_agent(model, [add_business_days], system_prompt="테스트", response_format=ChatAnswer)
    state = asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "5영업일 뒤는?"}]}))
    assert state["structured_response"].answer == "12월 11일까지입니다."
    assert [step["tool"] for step in extract_steps(state["messages"])] == ["add_business_days"]


def test_agent_endpoint_returns_steps(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.routers import agent as agent_router
    from app.schemas import ChatAnswer

    async def fake_run_agent(question, employee_id, thread_id):
        return {
            "answer": ChatAnswer(**ANSWER),
            "pending": None,
            "steps": [{"tool": "my_leave", "args": {}, "result": f"{employee_id} 기록"}],
        }

    monkeypatch.setattr(agent_router, "run_agent", fake_run_agent)
    app = FastAPI()
    app.include_router(agent_router.router)
    client = TestClient(app)

    response = client.post("/agent", json={"question": "내 연차?", "employee_id": "E002"})
    assert response.status_code == 200
    assert response.json()["steps"][0]["result"] == "E002 기록"
    assert client.post("/agent", json={"question": "내 연차?", "employee_id": "관리자"}).status_code == 422


def test_grade_tools():
    from evals.agent_eval import grade_tools, load_cases

    case = {"expected_tools": ["search_rules", "today|get_current_time"], "min_calls": {"search_rules": 2}}
    assert grade_tools(case, ["search_rules", "get_current_time", "search_rules"]) == []
    assert grade_tools(case, ["search_rules"]) == ["'today|get_current_time' 안 씀", "'search_rules'를 1번 씀 (최소 2번)"]
    assert grade_tools({"expected_tools": []}, ["search_rules"])
    assert grade_tools({}, ["아무거나"]) == []
    cases = load_cases()
    assert len(cases) == len({case["id"] for case in cases}) == 17
