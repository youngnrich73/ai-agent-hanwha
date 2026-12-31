# STEP 05 6장 도전 — MCP 서버 실행 실패 시 빈 도구 목록으로 진행하는지 확인한다.
import asyncio
from unittest.mock import patch

from app.agent import mcp_tools


async def main() -> None:
    broken_time_server = {**mcp_tools.MCP_SERVERS["time"], "command": "uvx-wrong"}
    # 이 실행 중에만 서버를 켜고, 캐시 없이 잘못된 명령으로 연결을 시도한다.
    with (
        patch.object(mcp_tools, "MCP_ENABLED", True),
        patch.object(mcp_tools, "_tools", None),
        patch.dict(mcp_tools.MCP_SERVERS, {"time": broken_time_server}),
    ):
        print(await mcp_tools.get_mcp_tools())


if __name__ == "__main__":
    asyncio.run(main())
