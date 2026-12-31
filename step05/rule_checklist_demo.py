# STEP 05 5장 도전 — 출장 복귀 체크리스트를 만든다 (LLM 호출 비용이 든다).
import asyncio

from app.agent.tools import rule_checklist


async def main() -> None:
    print(await rule_checklist.ainvoke({"topic": "출장 다녀와서 할 일"}))


if __name__ == "__main__":
    asyncio.run(main())
