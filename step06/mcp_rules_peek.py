# STEP 06 6장 — 우리 규정 MCP의 도구, 리소스, 프롬프트를 확인한다.
import argparse
import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient


async def main(*, http: bool = False, search: bool = True) -> None:
    server = (
        {"url": "http://127.0.0.1:8001/mcp", "transport": "streamable_http"} if http
        else {"command": sys.executable, "args": ["-m", "app.mcp_server"], "transport": "stdio"}
    )
    client = MultiServerMCPClient({"alab": server})
    tools = {tool.name: tool for tool in await client.get_tools()}
    for tool in tools.values():
        print(f"{tool.name:<12} 인자: {list(tool.args)}")
        print(f"{'':<12} 설명: {tool.description.splitlines()[0]}")

    article = await tools["get_article"].ainvoke({"article": "제26조"})
    print("\nget_article('제26조') →", article[0]["text"][:80])
    if search:
        found = await tools["search_rules"].ainvoke({"query": "연차 이월"})
        print("search_rules('연차 이월') →", found[0]["text"].splitlines()[0][:60])

    resources = await client.get_resources("alab", uris=["rules://articles"])
    print("\nrules://articles 앞 3줄:\n" + "\n".join(resources[0].as_string().splitlines()[:3]))
    prompt = await client.get_prompt("alab", "rule_question", arguments={"topic": "연차 이월"})
    print("\nrule_question →", prompt[0].text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="규정 MCP 서버에 연결합니다.")
    parser.add_argument("--http", action="store_true", help="실행 중인 로컬 HTTP 서버에 연결합니다.")
    parser.add_argument("--no-search", action="store_true", help="모델을 호출할 수 있는 검색 도구는 건너뜁니다.")
    args = parser.parse_args()
    asyncio.run(main(http=args.http, search=not args.no_search))
