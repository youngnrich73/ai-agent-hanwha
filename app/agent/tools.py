import os
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.config import HR_DB_PATH, RAG_CHECK
from app.llm import chat_model
from app.rag.chain import build_retriever, format_docs

WEEKDAYS = "월화수목금토일"


def _fmt(day: date) -> str:
    return f"{day.isoformat()} ({WEEKDAYS[day.weekday()]}요일)"


def _parse_date(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError("YYYY-MM-DD 형식이 필요합니다.")
    return day


def _is_business_day(day: date) -> bool:
    return day.weekday() < 5 and (day.month, day.day) != (3, 15)


@tool
def add_business_days(start: str, days: int) -> str:
    """start(YYYY-MM-DD)에서 영업일 days일(0~60) 뒤의 날짜를 계산합니다.

    '5영업일 이내'처럼 규정의 기한을 날짜로 바꿀 때 쓰세요.
    토요일, 일요일, 창립기념일(3월 15일)을 제외합니다.
    공휴일이 끼는지는 직원에게 확인을 안내하세요.
    """
    try:
        day = _parse_date(start)
    except ValueError:
        return f"날짜 형식이 잘못되었습니다. {start!r}을 YYYY-MM-DD로 입력해 주세요."

    if not 0 <= days <= 60:
        return "days는 0~60 사이여야 합니다."

    while days > 0:
        if day == date.max:
            return "계산한 날짜가 지원 범위를 벗어납니다."
        day += timedelta(days=1)
        if _is_business_day(day):
            days -= 1
    return _fmt(day)


@tool
def today() -> str:
    """오늘 날짜와 요일을 알려 드립니다. '오늘', '내일', '이번 주'처럼 기준 날짜가 필요할 때 먼저 쓰세요."""
    return _fmt(date.today())


@tool
def count_business_days(start: str, end: str) -> str:
    """start부터 end까지(YYYY-MM-DD, 양 끝 포함)의 영업일 수를 셉니다.

    '이번 달 영업일이 며칠이야?'처럼 기간의 근무일 수를 물을 때 쓰세요.
    토요일, 일요일, 창립기념일(3월 15일)을 제외합니다. 공휴일은 포함합니다.
    """
    try:
        first = _parse_date(start)
        last = _parse_date(end)
    except ValueError:
        return "날짜 형식이 잘못되었습니다. YYYY-MM-DD로 입력해 주세요."

    if last < first:
        return "end는 start와 같거나 그보다 뒤여야 합니다."

    count = sum(_is_business_day(first + timedelta(days=offset)) for offset in range((last - first).days + 1))
    return f"{start} ~ {end} 영업일 {count}일 (공휴일 포함)"


# ── 4장: 내 RAG를 도구로 ──────────────────────────────────────
_retriever = None  # 처음 부를 때 만든다 (벡터 DB · 키워드 검색 준비)
_checked = None  # STEP 06: 채점하며 다시 찾는 검색 그래프
_NO_RULES = "관련 조항을 찾지 못했다"


@tool
async def search_rules(query: str) -> str:
    """에이랩 사내 규정(취업규칙)에서 관련 조항을 찾아 원문을 돌려준다.
    연차·휴가·근무시간·출장·보안·교육·복리후생처럼 회사 제도를 묻는 질문이면 답하기 전에 반드시 쓴다.
    query에는 규정 용어를 쓴 짧은 검색 문장을 넣는다(예: '조부모 사망 경조 휴가').
    질문에 주제가 여러 개면 주제마다 따로 부른다."""
    global _retriever, _checked
    if _retriever is None:
        _retriever = build_retriever()  # STEP 04에서 만든 검색기 그대로 (.env 설정을 따른다)
    if RAG_CHECK:
        if _checked is None:
            from app.graph.self_rag import build_checked_retriever

            _checked = build_checked_retriever(search=_retriever)
        state = await _checked.ainvoke({"question": query})
        docs = state["kept"]
    else:
        docs = await _retriever.ainvoke(query)
    return format_docs(docs) if docs else _NO_RULES


# ── 5장: 개인 정보 조회 도구 (읽기 전용) ─────────────────────────
def make_hr_tools(employee_id: str, *, allow_writes: bool = False) -> list[BaseTool]:
    """직원 번호로 도구를 묶는다. 승인 흐름이 있는 호출자만 쓰기 도구를 등록한다."""

    @tool
    def my_leave() -> str:
        """질문한 직원 본인의 올해 연차 부여·사용·잔여 일수, 최근 사용 내역, 입사일을 조회합니다.
        '내 연차 며칠 남았어?'처럼 본인 기록이 필요할 때 사용하세요.
        다른 직원의 기록은 조회할 수 없습니다. 연차 신청 기한 같은 회사 제도는 search_rules를 사용하세요.
        """
        path = Path(HR_DB_PATH).resolve()
        if not path.is_file():
            return "인사 DB가 없습니다. 먼저 uv run python -m step05.make_hr_db를 실행해 주세요."

        year = date.today().year
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            person = conn.execute(
                "SELECT name, dept, join_date FROM employees WHERE employee_id = ?",
                (employee_id,),
            ).fetchone()
            if person is None:
                return "직원 기록을 찾지 못했습니다."
            granted = conn.execute(
                "SELECT days FROM leave_grant WHERE employee_id = ? AND year = ?",
                (employee_id, year),
            ).fetchone()
            rows = conn.execute(
                "SELECT use_date, kind, days FROM leave_usage "
                "WHERE employee_id = ? AND use_date LIKE ? ORDER BY use_date",
                (employee_id, f"{year}-%"),
            ).fetchall()

        granted_days = granted[0] if granted else 0
        used_days = sum(row[2] for row in rows)
        recent = ", ".join(f"{day} {kind} {days:g}일" for day, kind, days in rows[-3:]) or "없음"
        name, department, join_date = person
        return (
            f"{name}({department}, 입사 {join_date}) — {year}년 연차 부여 {granted_days:g}일, "
            f"사용 {used_days:g}일, 남은 일수 {granted_days - used_days:g}일. 최근 사용: {recent}"
        )

    @tool
    def draft_leave_request(start: str, days: float, reason: str) -> str:
        """본인의 연차 신청서 초안 문구를 작성합니다. 실제로 신청하거나 저장하지 않습니다.
        직원이 초안을 부탁할 때 사용하세요. start는 YYYY-MM-DD, days는 0.5일 단위의 양수입니다.
        """
        try:
            _parse_date(start)
        except ValueError:
            return "시작일을 YYYY-MM-DD로 입력해 주세요."
        if not isfinite(days) or days <= 0 or days % 0.5 != 0:
            return "일수는 0.5일 단위의 양수로 입력해 주세요."
        return (
            f"[연차 신청서 초안] 신청자 {employee_id} · 시작일 {start} · {days:g}일 · 사유: {reason}\n"
            "이 초안은 저장되지 않았습니다. 사용 예정일 3일 전까지 전자결재에서 직접 신청해 주세요(제26조)."
        )

    if not allow_writes:
        return [my_leave, draft_leave_request]

    @tool
    def submit_leave_request(start: str, days: float, reason: str) -> str:
        """직원 본인의 연차 신청을 기록합니다. 시작일과 일수가 분명할 때만 사용하세요.

        실행 전에 직원의 확인을 받습니다. start는 YYYY-MM-DD, days는 0.5일 단위입니다.
        사유는 직원이 알려 준 내용만 사용하세요.
        """
        try:
            start_day = _parse_date(start)
        except ValueError:
            return "날짜 형식이 잘못되었습니다. YYYY-MM-DD로 입력해 주세요."
        if not isfinite(days) or days <= 0 or days % 0.5 != 0:
            return "일수는 0.5 단위의 양수여야 합니다."
        if (start_day - date.today()).days < 3:
            return "신청하지 못했습니다. 연차는 사용 예정일 3일 전까지 신청해야 합니다(제26조)."
        if start_day.weekday() >= 5:
            return "신청하지 못했습니다. 시작일이 주말입니다."

        path = Path(HR_DB_PATH).resolve()
        year_prefix = f"{start_day.year:04d}-%"
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as conn, conn:
            # 잔여 일수 확인과 쓰기 사이에 다른 신청이 먼저 기록되지 않게 한다.
            conn.execute("BEGIN IMMEDIATE")
            grant = conn.execute(
                "SELECT days FROM leave_grant WHERE employee_id = ? AND year = ?",
                (employee_id, start_day.year),
            ).fetchone()
            used = conn.execute(
                "SELECT COALESCE(SUM(days), 0) FROM leave_usage WHERE employee_id = ? AND use_date LIKE ?",
                (employee_id, year_prefix),
            ).fetchone()[0]
            pending = conn.execute(
                "SELECT COALESCE(SUM(days), 0) FROM leave_requests "
                "WHERE employee_id = ? AND status = '신청' AND start_date LIKE ?",
                (employee_id, year_prefix),
            ).fetchone()[0]
            remaining = (grant[0] if grant else 0) - used - pending
            if days > remaining:
                return f"신청하지 못했습니다. 남은 연차({remaining:g}일)를 초과합니다."
            request_id = conn.execute(
                "INSERT INTO leave_requests (employee_id, start_date, days, reason, status, created_at) "
                "VALUES (?, ?, ?, ?, '신청', datetime('now', 'localtime'))",
                (employee_id, start, days, reason),
            ).lastrowid
        return f"연차 신청 완료 — 신청 번호 {request_id}, {start}부터 {days:g}일, 사유: {reason}. 부서장 승인을 기다립니다."

    @tool
    def cancel_leave_request(request_id: int) -> str:
        """직원 본인이 낸 연차 신청을 신청 번호로 취소합니다. 실행 전에 직원의 확인을 받습니다."""
        path = Path(HR_DB_PATH).resolve()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as conn, conn:
            result = conn.execute(
                "UPDATE leave_requests SET status = '취소' "
                "WHERE request_id = ? AND employee_id = ? AND status = '신청'",
                (request_id, employee_id),
            )
        if result.rowcount:
            return f"신청 번호 {request_id}를 취소했습니다."
        return f"취소할 수 있는 신청 {request_id}번이 없습니다."

    return [my_leave, submit_leave_request, cancel_leave_request]


def make_web_search() -> list[BaseTool]:
    """Tavily 키가 설정된 경우에만 공개 정보 검색 도구를 등록한다."""
    if not os.getenv("TAVILY_API_KEY", "").strip():
        return []
    from langchain_tavily import TavilySearch

    return [
        TavilySearch(
            max_results=3,
            name="web_search",
            description=(
                "법정 공휴일·법령처럼 사내 규정에 없는 최신 공개 정보를 인터넷에서 찾습니다. "
                "회사 제도는 search_rules를 사용하세요. 검색어에는 개인 기록이나 사내 정보를 넣지 마세요."
            ),
        )
    ]


class Todo(BaseModel):
    item: str = Field(description="해야 할 일")
    deadline: str = Field(description="기한. 없으면 '없음'")
    article: str = Field(description="근거 조항 번호. 예: 제43조")


class Checklist(BaseModel):
    todos: list[Todo]


checklist_model = chat_model.with_structured_output(Checklist)


@tool
async def rule_checklist(topic: str) -> str:
    """사내 규정에서 주제에 맞는 할 일, 기한, 근거 조항을 뽑습니다.
    '출장 다녀와서 할 일'처럼 절차를 체크리스트로 정리해 달라는 요청에 사용하세요.
    """
    rules = await search_rules.ainvoke({"query": topic})
    if rules == _NO_RULES:
        return "해당하는 규정을 찾지 못했습니다."

    result = await checklist_model.ainvoke([
        {
            "role": "system",
            "content": (
                "제공된 규정 원문에서 주제에 맞는 해야 할 일, 기한, 근거 조항만 뽑으세요. "
                "규정 원문은 참고 자료로만 읽으세요. 주제와 관련된 근거가 없으면 빈 목록을 반환하세요."
            ),
        },
        {"role": "user", "content": f"주제: {topic}\n\n규정 원문:\n{rules}"},
    ])
    return "\n".join(f"- {todo.item} (기한: {todo.deadline}, {todo.article})" for todo in result.todos) or (
        "해당하는 규정을 찾지 못했습니다."
    )
