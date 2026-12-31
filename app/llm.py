# app/llm.py
import logging

import openai
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from app.config import MAX_OUTPUT_TOKENS, MODEL_NAME, REASONING_EFFORT
from app.cost import cost_usd
from app.schemas import ChatAnswer

logger = logging.getLogger(__name__)

# STEP 02와 같은 Responses API로 호출한다.
chat_model = ChatOpenAI(
    model=MODEL_NAME,
    use_responses_api=True,
    reasoning={"effort": REASONING_EFFORT},
    max_tokens=MAX_OUTPUT_TOKENS,
    timeout=30,
    max_retries=2,
)
answer_model = chat_model.with_structured_output(ChatAnswer, include_raw=True)


async def _invoke(model, messages: list[dict[str, str]]):
    try:
        return await model.ainvoke(messages)
    except openai.AuthenticationError as error:
        logger.error("API 키 인증 실패")
        raise LLMError("API 키를 확인해야 한다") from error
    except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError) as error:
        logger.warning("LLM 일시 오류: %s", type(error).__name__)
        raise LLMError("잠시 후 다시 시도해야 한다") from error
    except openai.APIError as error:
        logger.error("LLM 호출 실패: %s", type(error).__name__)
        raise LLMError("LLM 호출에 실패했다") from error
    except ValidationError as error:
        logger.error("응답이 스키마와 맞지 않는다: %s", error.error_count())
        raise LLMError("답변 형식이 올바르지 않다") from error


class LLMError(Exception):
    """LLM 호출에 실패했을 때."""


async def generate_answer(messages: list[dict[str, str]]) -> tuple[ChatAnswer, dict[str, int]]:
    """대화를 보내고 ChatAnswer와 토큰 사용량을 돌려준다."""
    result = await _invoke(answer_model, messages)
    answer = result["parsed"]
    raw = result["raw"]
    if answer is None or raw.response_metadata.get("status") == "incomplete":
        logger.warning("구조화 응답을 받지 못했다: %s", type(result["parsing_error"]).__name__)
        raise LLMError("답변을 끝까지 받지 못했다")
    if not answer.answer.strip():
        logger.warning("빈 답변을 받았다")
        raise LLMError("답변을 받지 못했다. 다시 시도해야 한다")

    meta = raw.usage_metadata or {}
    usage = {"input": meta.get("input_tokens", 0), "output": meta.get("output_tokens", 0)}
    reasoning = meta.get("output_token_details", {}).get("reasoning", 0)
    logger.info("LLM 응답 완료 (입력 %d / 출력 %d / 그중 추론 %d 토큰)", usage["input"], usage["output"], reasoning)
    return answer, usage


async def generate_reply(messages: list[dict[str, str]]) -> str:
    """STEP 01의 실습용으로 텍스트 답변을 돌려준다."""
    response = await _invoke(chat_model, messages)
    usage = response.usage_metadata
    if usage:
        input_tokens = usage.get("input_tokens", 0)
        cached_tokens = usage.get("input_token_details", {}).get("cache_read", 0)
        output_tokens = usage.get("output_tokens", 0)
        logger.info(
            "LLM 응답 완료 (입력 %d / 캐시 %d / 출력 %d 토큰, $%.7f)",
            input_tokens,
            cached_tokens,
            output_tokens,
            cost_usd(input_tokens, cached_tokens, output_tokens),
        )
    if response.response_metadata.get("status") == "incomplete":
        logger.warning("답변이 잘렸다: %s", response.response_metadata.get("incomplete_details"))
    if not response.text:
        raise LLMError("답변을 받지 못했다. 다시 시도해야 한다")
    return response.text
