# step05/mcp_peek.py — 6장: MCP 서버가 어떤 도구를 내놓는지 본다 (LLM을 부르지 않는다)
import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agent.mcp_tools import MCP_SERVERS


async def main() -> None:
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()  # 서버를 띄우고 → 도구 목록을 묻고 → LangChain 도구로 바꾼다
    tools_by_name = {t.name: t for t in tools}
    for t in tools:
        print(f"{t.name:<18} 인자: {list(t.args)}")
        print(f"{'':<18} 설명: {t.description[:60]}")
    result = await tools_by_name["get_current_time"].ainvoke({"timezone": "Asia/Seoul"})
    print("\n직접 호출:", result[0]["text"])

    converted = await tools_by_name["convert_time"].ainvoke({
        "source_timezone": "Asia/Seoul",
        "time": "15:00",
        "target_timezone": "America/New_York",
    })
    print("\n서울 15:00 → 뉴욕:", converted[0]["text"])


if __name__ == "__main__":
    asyncio.run(main())
