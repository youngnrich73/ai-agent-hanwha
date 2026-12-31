# step03/lc_cost.py — 1장 확장 실습: 구조화 응답의 비용 계산
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.config import SYSTEM_PROMPT
from app.cost import cost_usd
from app.schemas import ChatAnswer

load_dotenv()

llm = ChatOpenAI(model="gpt-6-luna", use_responses_api=True, reasoning={"effort": "none"})
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "노트북을 집에 가져가도 돼?"},
]
result = llm.with_structured_output(ChatAnswer, include_raw=True).invoke(messages)
if result["parsing_error"] is not None:
    raise result["parsing_error"]

usage = result["raw"].usage_metadata or {}
input_tokens = usage.get("input_tokens", 0)
cached_tokens = usage.get("input_token_details", {}).get("cache_read", 0)
output_tokens = usage.get("output_tokens", 0)

print("답변:", result["parsed"])
print(f"입력 {input_tokens} / 캐시 {cached_tokens} / 출력 {output_tokens} 토큰")
print(f"이번 호출 비용: ${cost_usd(input_tokens, cached_tokens, output_tokens):.7f}")
