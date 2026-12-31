# step05/mcp_agent.py — 6장: MCP 도구를 에이전트에 붙인다 (LLM 호출 비용이 든다)
import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agent.mcp_tools import MCP_SERVERS
from app.agent.service import extract_steps
from app.agent.tools import add_business_days, search_rules
from app.llm import chat_model
from app.prompts import load_prompt
from app.schemas import ChatAnswer

QUESTIONS = [
    "오늘 출장에서 돌아왔으면 출장 보고서는 언제까지 내야 해?",
    "내가 뉴욕 지사와 서울 시간 오전 10시에 회의하면 뉴욕은 몇 시야?",
]


async def main() -> None:
    mcp_tools = await MultiServerMCPClient(MCP_SERVERS).get_tools()
    agent = create_agent(
        chat_model,
        [search_rules, add_business_days, *mcp_tools],  # 내가 만든 도구와 MCP 도구를 똑같이 섞는다
        system_prompt=load_prompt("agent", company="에이랩 주식회사"),
        response_format=ChatAnswer,
    )
    for question in QUESTIONS:
        state = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
        steps = extract_steps(state["messages"])
        print("\nQ.", question)
        print("  호출 도구:", [step["tool"] for step in steps])
        for step in steps:
            preview = step["result"].partition("\n")[0][:50]
            print(f"  {step['tool']}({step['args']}) → {preview}")
        print("  답:", state["structured_response"].answer)


if __name__ == "__main__":
    asyncio.run(main())
