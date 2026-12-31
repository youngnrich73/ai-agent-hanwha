# app/routers/agent.py — 대화방을 기억하고 연차 요청의 결정을 받는 업무 도우미 API
import logging
from typing import Annotated, Literal

import openai
from fastapi import APIRouter, HTTPException, status
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app.agent.service import PendingApprovalError, resume_agent, run_agent
from app.guards import looks_like_injection

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])
EmployeeId = Annotated[str, Field(pattern=r"^E\d{3}$")]
ThreadId = Annotated[str, Field(pattern=r"^[\w-]{1,40}$")]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["내 연차 며칠 남았어?"])
    history: list[Turn] = Field(default_factory=list, max_length=6)
    employee_id: EmployeeId = "E001"  # STEP 07에서 인증으로 바꾼다
    thread_id: ThreadId | None = None


class ResumeRequest(BaseModel):
    employee_id: EmployeeId = "E001"
    thread_id: ThreadId = "default"
    type: Literal["approve", "edit", "reject"]
    args: dict = Field(default_factory=dict)
    reason: str = Field(default="", max_length=200)
    approval_id: str | None = Field(default=None, max_length=300)


class AgentStep(BaseModel):
    tool: str
    args: dict
    result: str


class Pending(BaseModel):
    tool: str
    args: dict
    note: str | None = None
    approval_id: str


class AgentResponse(BaseModel):
    answer: str | None = None
    category: str | None = None
    found_in_rules: bool = False
    sources: list[str] = Field(default_factory=list)
    steps: list[AgentStep]  # 어떤 도구를 어떤 순서로 썼는지
    pending: Pending | None = None


async def _run(coro) -> AgentResponse:
    try:
        out = await coro
    except PendingApprovalError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except GraphRecursionError as e:
        logger.warning("에이전트가 단계 상한에 걸렸습니다.")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="질문을 나눠서 다시 물어 주세요.") from e
    except openai.APIError as e:
        logger.exception("에이전트 실행 실패")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="LLM 호출에 실패했습니다. 잠시 후 다시 시도해 주세요.") from e

    steps = [AgentStep(tool=s["tool"], args=s["args"], result=s["result"][:500]) for s in out["steps"]]
    if pending := out.get("pending"):
        logger.info("승인 대기: %s", pending["tool"])
        return AgentResponse(steps=steps, pending=Pending(**pending))

    answer = out["answer"]
    logger.info("에이전트 도구 %s → 답변 근거 %s", [step.tool for step in steps], answer.sources)
    return AgentResponse(
        answer=answer.answer,
        category=answer.category,
        found_in_rules=answer.found_in_rules,
        sources=answer.sources,
        steps=steps,
    )


@router.post("", response_model=AgentResponse)
async def agent(req: AgentRequest):
    if looks_like_injection(req.question):
        logger.warning("프롬프트 인젝션 의심 입력")
    history = {"history": [turn.model_dump() for turn in req.history]} if req.history else {}
    return await _run(run_agent(req.question, req.employee_id, req.thread_id, **history))


@router.post("/resume", response_model=AgentResponse)
async def resume(req: ResumeRequest):
    decision = req.model_dump(include={"type", "args", "reason", "approval_id"})
    return await _run(resume_agent(decision, req.employee_id, req.thread_id))
