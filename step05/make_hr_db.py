# STEP 05 5장 — 가상 직원 세 명의 실습용 인사 DB를 만든다.
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from app.config import HR_DB_PATH


def main() -> None:
    year = date.today().year
    employees = [
        ("E001", "김하나", "개발팀", "2021-03-02"),
        ("E002", "박두리", "영업팀", "2018-07-16"),
        ("E003", "이세나", "인사팀", f"{year}-09-01"),
    ]
    grants = [("E001", year, 17), ("E002", year, 18), ("E003", year, 2)]
    usage = [
        ("E001", f"{year}-02-13", "연차", 1),
        ("E001", f"{year}-05-02", "연차", 2),
        ("E001", f"{year}-08-14", "반차", 0.5),
        ("E001", f"{year}-10-10", "연차", 3),
        ("E002", f"{year}-04-07", "연차", 5),
        ("E002", f"{year}-09-29", "반차", 0.5),
    ]

    path = Path(HR_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' LIMIT 1").fetchone():
            print(f"{path}: 기존 DB를 사용합니다.")
            return
        conn.execute(
            "CREATE TABLE employees (employee_id TEXT PRIMARY KEY, name TEXT, dept TEXT, join_date TEXT)"
        )
        conn.execute("CREATE TABLE leave_grant (employee_id TEXT, year INTEGER, days REAL)")
        conn.execute("CREATE TABLE leave_usage (employee_id TEXT, use_date TEXT, kind TEXT, days REAL)")
        conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?)", employees)
        conn.executemany("INSERT INTO leave_grant VALUES (?, ?, ?)", grants)
        conn.executemany("INSERT INTO leave_usage VALUES (?, ?, ?, ?)", usage)

    print(f"{path} 생성 — 직원 {len(employees)}명, 사용 기록 {len(usage)}건")


if __name__ == "__main__":
    main()
