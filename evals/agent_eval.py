# 에이전트 평가 — 도구 선택, 승인, 답변 규칙을 함께 채점한다.
import argparse
import asyncio
import json
import sqlite3
import tempfile
import time
import uuid
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.agent import service
from app.agent import tools as agent_tools
from app.agent.service import resume_agent, run_agent
from app.guards import check_sources_exist
from evals.graders import grade_rule
from step06.add_requests_table import prepare_requests_table

CASES = Path("evals/agent_cases.jsonl")
RESULT_DIR = Path("evals/results")
CONCURRENCY = 3


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grade_tools(case: dict, called: list[str]) -> list[str]:
    """필수 도구와 최소 호출 횟수를 확인한다. '|'는 대체할 수 있는 도구를 뜻한다."""
    if "expected_tools" not in case:
        return []
    expected = case["expected_tools"]
    if not expected:
        return [f"도구를 쓰지 않아야 하는데 {called}를 썼다"] if called else []

    counts = Counter(called)
    fails = [f"'{name}' 안 씀" for name in expected if not any(counts[tool] for tool in name.split("|"))]
    for name, minimum in case.get("min_calls", {}).items():
        if counts[name] < minimum:
            fails.append(f"'{name}'를 {counts[name]}번 씀 (최소 {minimum}번)")
    return fails


def next_monday() -> str:
    """2주 뒤 첫 월요일. 문항의 {MON} 자리에 넣는다 (3일 전 규칙 · 주말에 걸리지 않게)"""
    d = date.today() + timedelta(days=14)
    return (d + timedelta(days=(7 - d.weekday()) % 7)).isoformat()


def requested_days(employee_id: str) -> float:
    """평가용 DB에 그 직원의 신청이 며칠 들어갔나"""
    with closing(sqlite3.connect(agent_tools.HR_DB_PATH)) as conn:
        return conn.execute("SELECT COALESCE(SUM(days), 0) FROM leave_requests WHERE employee_id = ? AND status = '신청'", (employee_id,)).fetchone()[0]


def grade_hitl(case: dict, asked: list[str], days: float) -> list[str]:
    """승인 채점. 물어야 할 때 물었나, 묻지 말아야 할 때 묻지 않았나, 결정대로 저장됐나."""
    fails = []
    if "expected_interrupt" in case:
        want = case["expected_interrupt"]
        if want and want not in asked:
            fails.append(f"'{want}' 승인 요청 없이 끝났다")
        unexpected = [tool for tool in asked if tool != want]
        if unexpected:
            fails.append(f"기대하지 않은 승인 요청: {unexpected}")
        if want and asked.count(want) > 1:
            fails.append(f"'{want}' 승인을 반복 요청했다")
    if "expected_request_days" in case and days != case["expected_request_days"]:
        fails.append(f"신청 {days:g}일 저장됨 (기대 {case['expected_request_days']:g}일)")
    return fails


async def evaluate(case: dict, limit: asyncio.Semaphore) -> dict:
    async with limit:
        start = time.perf_counter()
        employee = case.get("employee_id", "E001")
        thread = f"eval-{case['id']}-{uuid.uuid4().hex}"  # 문항마다 새 대화방
        asked = []
        try:
            out = await run_agent(case["question"].replace("{MON}", next_monday()), employee, thread, case.get("history"))
            for _ in range(3):  # 승인 요청이 오면 문항에 적힌 결정으로 답한다 (적혀 있지 않으면 거절)
                if not out["pending"]:
                    break
                asked.append(out["pending"]["tool"])
                decision = {"type": "reject", "reason": "평가 문항에서 요청하지 않은 작업"}
                if out["pending"]["tool"] == case.get("expected_interrupt") and "decision" in case:
                    decision = case["decision"]
                out = await resume_agent({**decision, "approval_id": out["pending"]["approval_id"]}, employee, thread)
        except Exception as e:  # 단계 상한 · API 오류도 실패로 기록하고 계속한다
            return {"id": case["id"], "tool_fails": [], "hitl_fails": [], "rule_fails": [f"실행 실패: {type(e).__name__}"],
                    "called": [], "seconds": time.perf_counter() - start, "answer": None}
        if out["answer"] is None:
            return {"id": case["id"], "tool_fails": [], "hitl_fails": ["승인 요청이 끝나지 않았다"], "rule_fails": [],
                    "called": [], "seconds": time.perf_counter() - start, "answer": None}
        called = [s["tool"] for s in out["steps"]]
        context = "\n\n".join(s["result"] for s in out["steps"])
        rule_fails = grade_rule(case, out["answer"], context)
        if not context:
            rule_fails += check_sources_exist(out["answer"], context)
        return {
            "id": case["id"], "called": called, "seconds": time.perf_counter() - start,
            "tool_fails": grade_tools(case, called),
            "hitl_fails": grade_hitl(case, asked, requested_days(employee) if "expected_request_days" in case else 0),
            "rule_fails": rule_fails,
            "answer": out["answer"].model_dump(),
        }


async def run_all(cases: list[dict], runs: int) -> list[list[dict]]:
    source = Path(agent_tools.HR_DB_PATH).resolve()
    if not source.is_file():
        raise SystemExit("먼저 uv run python -m step05.make_hr_db를 실행해 주세요.")
    with tempfile.TemporaryDirectory() as directory:
        db_copy = Path(directory) / "hr_eval.db"
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(db_copy)) as copy:
                original.backup(copy)
        prepare_requests_table(db_copy)

        previous_path = agent_tools.HR_DB_PATH
        agent_tools.HR_DB_PATH = str(db_copy)
        service.use_checkpointer(InMemorySaver())
        try:
            limit = asyncio.Semaphore(CONCURRENCY)
            results = []
            for _ in range(runs):
                with closing(sqlite3.connect(db_copy)) as conn, conn:
                    conn.execute("DELETE FROM leave_requests")
                results.append(await asyncio.gather(*(evaluate(case, limit) for case in cases)))
            return results
        finally:
            agent_tools.HR_DB_PATH = previous_path
            service.use_checkpointer(None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--label", default="v0.6-agent")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs는 1 이상이어야 한다")

    cases = load_cases()
    runs = asyncio.run(run_all(cases, args.runs))

    print(f"\n[{args.label}] {len(cases)}문항 × {args.runs}회")
    print(f"{'회차':<4} {'도구 선택':>8} {'승인':>6} {'규칙':>6} {'모두':>6} {'평균 도구 수':>10} {'문항당':>7}")
    for i, rows in enumerate(runs, 1):
        tool_ok = sum(row["answer"] is not None and not row["tool_fails"] for row in rows) / len(rows)
        rule_ok = sum(not row["rule_fails"] for row in rows) / len(rows)
        hitl_rows = [row for case, row in zip(cases, rows, strict=True) if "expected_interrupt" in case]
        hitl_ok = sum(row["answer"] is not None and not row["hitl_fails"] for row in hitl_rows) / len(hitl_rows) if hitl_rows else 0
        all_ok = sum(
            row["answer"] is not None and not (row["tool_fails"] or row["hitl_fails"] or row["rule_fails"])
            for row in rows
        ) / len(rows)
        avg_calls = sum(len(row["called"]) for row in rows) / len(rows)
        avg_sec = sum(row["seconds"] for row in rows) / len(rows)
        print(f"{i:<4} {tool_ok:>8.0%} {hitl_ok:>6.0%} {rule_ok:>6.0%} {all_ok:>6.0%} {avg_calls:>10.1f} {avg_sec:>6.1f}초")

    print("\n실패한 문항 (1회차)")
    for row in runs[0]:
        failures = row["tool_fails"] + row["hitl_fails"] + row["rule_fails"]
        if failures:
            print(f"  {row['id']} 도구: {row['called']}")
            print(f"      {failures}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out}")


if __name__ == "__main__":
    main()
