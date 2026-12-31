# step03/lc_prompt2.py — 1장 기본 실습: 근속 연수 추가
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "너는 {company}의 사내 규정 도우미다. 질문한 사람의 근속 연수는 {years}년이다. {style}으로 답한다."),
    ("user", "{question}"),
])
values = {"company": "에이랩 주식회사", "style": "존댓말 한 문장", "question": "연차는 뭐야?"}
print("변수 목록:", prompt.input_variables)

try:
    prompt.invoke(values)
except KeyError as error:
    print("years를 빠뜨렸을 때:", error)

filled = prompt.invoke({**values, "years": 2})
for message in filled.to_messages():
    print(f"[{message.type}] {message.content}")

llm = ChatOpenAI(model="gpt-6-luna", use_responses_api=True, reasoning={"effort": "none"})
print("답변:", llm.invoke(filled).text)
