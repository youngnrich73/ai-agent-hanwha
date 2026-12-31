# app/graph/agent_graph.py — 에이전트 루프를 LangGraph 그래프로 만든다 (STEP 06 1장)
import json
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from app.config import MEMORY_KEEP_TURNS
from app.prompts import load_prompt
from app.schemas import ChatAnswer


RISKY_TOOLS = {"submit_leave_request", "cancel_leave_request"}


class AgentState(TypedDict):
    """그래프가 노드 사이에서 주고받는 상태."""

    messages: Annotated[list[AnyMessage], add_messages]  # 대화와 도구 실행 기록
    answer: dict | None  # 검증한 ChatAnswer를 딕셔너리로 보관한다
    summary: NotRequired[str]  # 오래된 대화의 누적 요약


def build_agent_graph(
    model, tools: list[BaseTool], system_prompt: str, checkpointer=None, summarizer=None,
    *, keep_turns: int | None = None,
):
    """도구와 응답을 연결하고, 요약 모델을 받으면 오래된 대화를 줄인다."""
    if keep_turns is None:
        keep_turns = MEMORY_KEEP_TURNS
    if summarizer is not None and keep_turns < 1:
        raise ValueError("보존할 대화 수는 1 이상이어야 합니다.")
    tools_by_name = {tool.name: tool for tool in tools}
    risky_tools = RISKY_TOOLS & tools_by_name.keys()
    if risky_tools and (checkpointer is None or checkpointer is False):
        raise ValueError("승인이 필요한 도구에는 체크포인터가 필요합니다.")
    llm = model.bind_tools([*tools, ChatAnswer], tool_choice="any")
    tool_node = ToolNode(tools, handle_tool_errors=True)

    async def call_model(state: AgentState) -> dict:
        """① 대화를 보고 다음에 실행할 도구나 최종 답을 고른다."""
        system = system_prompt
        if state.get("summary"):
            system += f"\n\n# 앞 대화 요약\n{state['summary']}"
        ai = await llm.ainvoke([SystemMessage(system), *state["messages"]])
        return {"messages": [ai]}

    async def summarize(state: AgentState) -> dict:
        """이전 요약에 오래된 문답을 합치고 요약한 원본 메시지를 제거한다."""
        old = _old_messages(state["messages"], keep_turns)
        lines = [f"이전 요약: {state['summary']}"] if state.get("summary") else []
        for message in old:
            line = _summary_line(message)
            if line:
                lines.append(line)

        result = await summarizer.ainvoke([
            SystemMessage(load_prompt("summarize")),
            HumanMessage("\n".join(lines)),
        ])
        summary = result.text.strip()
        if not summary:
            return {}
        return {"summary": summary, "messages": [RemoveMessage(id=message.id) for message in old]}

    def answer(state: AgentState) -> dict:
        """답하기 도구(ChatAnswer)의 인자를 꺼내 답으로 만든다."""
        ai: AIMessage = state["messages"][-1]
        # 다음 대화에서 다시 쓸 수 있도록 각 도구 호출에 결과 메시지를 남긴다.
        done = [ToolMessage("답을 전달했다", tool_call_id=call["id"]) for call in ai.tool_calls]
        for call in ai.tool_calls:
            if call["name"] == "ChatAnswer":
                return {"answer": ChatAnswer(**call["args"]).model_dump(), "messages": done}

        text = ai.text or "같은 도구 요청을 반복해 중단했습니다. 질문을 조금 바꿔 다시 물어 주세요."
        plain_answer = ChatAnswer(answer=text, category="기타", found_in_rules=False, sources=[])
        return {"answer": plain_answer.model_dump(), "messages": done}

    def route_after_model(state: AgentState) -> str:
        ai: AIMessage = state["messages"][-1]
        names = {call["name"] for call in ai.tool_calls}
        if names and "ChatAnswer" not in names:
            previous_calls = set()
            for message in reversed(state["messages"][:-1]):
                if isinstance(message, HumanMessage):
                    break
                if isinstance(message, AIMessage):
                    previous_calls.update(_call_key(call) for call in message.tool_calls)
            if all(_call_key(call) in previous_calls for call in ai.tool_calls):
                return "answer"
        if names & risky_tools:
            return "approve"
        if not names or "ChatAnswer" in names:
            return "answer"
        return "tools"

    def route_start(state: AgentState) -> str:
        return "summarize" if _old_messages(state["messages"], keep_turns) else "model"

    async def review_call(call: ToolCall):
        pending = {"tool": call["name"], "args": call["args"], "call_id": call["id"]}
        if call["name"] == "submit_leave_request" and "my_leave" in tools_by_name:
            pending["note"] = await tools_by_name["my_leave"].ainvoke({})
        return interrupt(pending)

    @task
    async def execute_reviewed_call(call: ToolCall) -> ToolMessage:
        result = await tool_node.ainvoke([{**call, "type": "tool_call"}])
        return result["messages"][0]

    async def approve(state: AgentState) -> dict:
        """같은 모델 응답의 결정을 모두 받은 뒤, 호출 순서대로 처리한다."""
        ai: AIMessage = state["messages"][-1]
        decisions = {}
        # 노드가 재개될 때 다시 실행되므로 이 단계에는 조회와 중단만 둔다.
        for call in ai.tool_calls:
            if call["name"] in risky_tools:
                decisions[call["id"]] = await review_call(call)

        results = []
        for call in ai.tool_calls:
            call_id = call["id"]
            if call["name"] == "ChatAnswer":
                results.append(ToolMessage("도구 결과를 확인한 뒤 답변해 주세요.", tool_call_id=call_id))
                continue
            if call_id not in decisions:
                results.append(await execute_reviewed_call(call))
                continue

            decision = decisions[call_id]
            action = decision.get("type") if isinstance(decision, dict) else None
            if action == "approve":
                results.append(await execute_reviewed_call(call))
            elif action == "edit" and isinstance(changes := decision.get("args"), dict):
                schema = tools_by_name[call["name"]].tool_call_schema.model_json_schema()
                if changes.keys() <= schema["properties"].keys():
                    args = {**call["args"], **changes}
                    message = await execute_reviewed_call({**call, "args": args})
                    results.append(message.model_copy(update={
                        "content": f"직원이 수정한 값: {args}. {message.text}",
                        "additional_kwargs": {**message.additional_kwargs, "approved_args": args},
                    }))
                else:
                    results.append(ToolMessage("수정할 수 없는 인자가 있어 실행하지 않았습니다.", tool_call_id=call_id))
            else:
                reason = decision.get("reason") if action == "reject" else None
                text = f"직원이 승인하지 않아 실행하지 않았습니다. 사유: {reason or '없음'}. 같은 요청을 다시 시도하지 않습니다."
                if action == "reject":
                    text = f"직원이 거절했습니다. {text}"
                results.append(ToolMessage(text, tool_call_id=call_id))
        return {"messages": results}

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    # ② 도구 실행 → ③ 결과를 메시지로 관찰한다. 도구 오류도 메시지로 남긴다.
    graph.add_node("tools", tool_node)
    graph.add_node("answer", answer)
    if summarizer is None:
        graph.add_edge(START, "model")
    else:
        graph.add_node("summarize", summarize)
        graph.add_conditional_edges(START, route_start, ["summarize", "model"])
        graph.add_edge("summarize", "model")
    routes = ["tools", "answer"]
    if risky_tools:
        graph.add_node("approve", approve)
        graph.add_edge("approve", "model")
        routes.append("approve")
    graph.add_conditional_edges("model", route_after_model, routes)
    graph.add_edge("tools", "model")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=checkpointer)


def _call_key(call: ToolCall) -> tuple[str, str]:
    return call["name"], json.dumps(call["args"], sort_keys=True, ensure_ascii=False)


def _old_messages(messages: list[AnyMessage], keep_turns: int) -> list[AnyMessage]:
    """도구 호출과 결과가 갈라지지 않도록 질문이 시작되는 위치에서 자른다."""
    starts = [index for index, message in enumerate(messages) if isinstance(message, HumanMessage)]
    if len(starts) <= keep_turns:
        return []
    return messages[:starts[-keep_turns]]


def _summary_line(message: AnyMessage) -> str:
    """요약에는 직원의 질문과 최종 답변을 남긴다."""
    if isinstance(message, HumanMessage):
        return f"직원: {message.text}"
    if isinstance(message, AIMessage):
        for call in message.tool_calls:
            if call["name"] == "ChatAnswer":
                return f"도우미: {call['args'].get('answer', '')}"
        if not message.tool_calls and message.text:
            return f"도우미: {message.text}"
    return ""
