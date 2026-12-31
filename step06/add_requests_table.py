# STEP 06 4장 — 실습용 인사 DB에 연차 신청 테이블을 추가한다.
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from app.config import HR_DB_PATH


def prepare_requests_table(path: str | Path) -> tuple[int, int]:
    """신청 테이블과 다음 해의 실습용 연차 부여 데이터를 준비한다."""
    path = Path(path).resolve()
    next_year = date.today().year + 1
    next_grants = [("E001", 17), ("E002", 19), ("E003", 11)]
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS leave_requests (
                request_id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                start_date TEXT NOT NULL,
                days REAL NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.executemany(
            """INSERT INTO leave_grant (employee_id, year, days)
               SELECT ?, ?, ?
               WHERE EXISTS (SELECT 1 FROM employees WHERE employee_id = ?)
               AND NOT EXISTS (SELECT 1 FROM leave_grant WHERE employee_id = ? AND year = ?)""",
            [(employee_id, next_year, days, employee_id, employee_id, next_year) for employee_id, days in next_grants],
        )
        count = conn.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0]
    return count, next_year


def main() -> None:
    if not Path(HR_DB_PATH).is_file():
        raise SystemExit("인사 DB가 없습니다. 먼저 uv run python -m step05.make_hr_db를 실행해 주세요.")
    count, next_year = prepare_requests_table(HR_DB_PATH)
    print(f"{HR_DB_PATH}: leave_requests 테이블 준비 완료 (신청 기록 {count}건), {next_year}년 연차 부여 확인")


if __name__ == "__main__":
    main()
