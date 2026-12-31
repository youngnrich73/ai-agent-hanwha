# 사내 규정 도우미 v0.6

사내 규정 문서를 검색해 근거 조항과 함께 답하는 LLM 챗봇. 화면(Streamlit)과 서버(FastAPI)가 분리되어 있다.
하이브리드 검색, 질문 다시 쓰기, 리랭커를 설정으로 켜고 끌 수 있고 앞 대화를 이어 물을 수 있다.
업무 도우미(`/agent`)는 LangGraph로 실행하며 대화를 SQLite에 저장한다. 연차 신청과 취소는 화면에서 직원이 승인한 뒤 처리한다.

## 설치
1. `uv sync`를 실행한다.
2. `.env.example`을 복사해 이름을 `.env`로 바꾸고, 받은 API 키와 LangSmith 키를 넣는다.
3. `uv run python -m step05.make_hr_db`로 실습용 인사 DB를 만든다. 해가 바뀌면 다시 실행한다.
4. 웹 검색을 쓰려면 `TAVILY_API_KEY`를 넣는다. MCP 시간 도구를 쓰려면 `uvx mcp-server-time --help`로 실행을 확인한 뒤 `MCP_ENABLED=true`로 설정한다.
5. `uv run python -m step06.add_requests_table`로 연차 신청 테이블을 준비한다.

## 실행
```bash
uv run uvicorn app.main:app --reload   # 서버 (http://127.0.0.1:8000/docs)
uv run streamlit run ui.py             # 화면 (http://127.0.0.1:8501)
```

## 문서
- `data/docs/alab_rules.txt`는 에이랩 취업규칙(가상) 62개 조항을 담고 있다. PDF, HWP, DOCX도 제공한다.
- 벡터 검색은 조항 단위로 잘라 `text-embedding-3-small`로 임베딩한 뒤 Chroma에 저장한다. 키워드 검색은 같은 규정 문서에서 Kiwi와 BM25로 검색한다.
- `RULES_PATH`나 `CHUNK_HEADER`를 바꾸면 해당 설정 전용 `VECTORDB_DIR`을 지정한다. 해당 경로에 DB가 없으면 첫 벡터 검색에서 만든다.

## 검색 설정 (`.env`)

| 키 | 수업 권장값 | 설명 |
|---|---|---|
| `RULES_PATH` | `data/docs/alab_rules.txt` | 검색할 규정 문서 |
| `VECTORDB_DIR` | `data/vectordb_v04` | txt와 장 머리말로 만든 Chroma DB |
| `CHUNK_HEADER` | `chapter` | 벡터 검색용 조항 앞에 장 이름 추가 (`none` / `chapter`) |
| `SEARCH_MODE` | `hybrid` | 검색 방법 (`vector` / `keyword` / `hybrid`) |
| `QUERY_REWRITE` | `rewrite` | 검색어 다시 쓰기 (`none` / `rewrite` / `multi`) |
| `RERANKER` | `none` | 후보 다시 정렬 (`none` / `flashrank` / `cross-encoder`) |
| `FETCH_K` | `12` | 리랭커에 넘길 후보 수 |
| `TOP_K` | `4` | 답변에 사용할 조항 수 |

로컬 32문항 기록에서 `hybrid + rewrite`는 Hit@4 100%였다. 리랭커를 추가한 실행에서도 Hit@4는 100%였고 평균 검색 시간은 1.80초에서 10.67초로 늘어, 수업 기본값은 리랭커 없이 실행한다.

## 업무 도우미 (에이전트)

| 도구 | 하는 일 | 조건 |
|---|---|---|
| `search_rules` | 사내 규정 검색 | `RAG_CHECK=true`이면 관련성을 채점하고 부족하면 검색어를 바꿔 다시 찾는다 |
| `my_leave` | 선택한 직원의 연차 현황 조회 | 읽기 전용 |
| `submit_leave_request` | 선택한 직원의 연차 신청 | 승인 뒤 신청 기한, 주말, 잔여 일수를 검사한다 |
| `cancel_leave_request` | 선택한 직원의 연차 신청 취소 | 승인 뒤 신청 번호와 신청자를 확인한다 |
| `add_business_days` | 영업일 계산 | 주말과 창립기념일 제외 |
| `get_current_time` / `today` | 오늘 날짜 확인 | MCP에 연결되면 시간 도구를 쓰고, 그 외에는 `today`를 쓴다 |
| `web_search` | 공개 정보 검색 | `TAVILY_API_KEY`가 있을 때 |

| 설정 | 기본값 | 설명 |
|---|---|---|
| `HR_DB_PATH` | `data/hr.db` | 실습용 인사 DB |
| `AGENT_MAX_STEPS` | `6` | 도구 호출 단계 상한. 넘으면 HTTP 503을 반환한다 |
| `MCP_ENABLED` | `false` | MCP 시간 서버 사용 |
| `TAVILY_API_KEY` | 빈 값 | 웹 검색용 키 |
| `RAG_CHECK` | `false` | 업무 도우미가 찾은 조항의 관련성을 점검한다 |
| `RAG_MAX_RETRIES` | `1` | 검색어를 바꿔 다시 찾는 최대 횟수 |
| `MEMORY_KEEP_TURNS` | `3` | 요약 없이 보관하는 최근 질문 수 |
| `CHECKPOINT_DB` | `data/checkpoints.db` | 대화와 승인 대기를 저장하는 SQLite 파일 |

대화방은 `employee_id`와 `thread_id`로 구분한다. 화면에서 대화를 초기화하면 새 대화방을 사용한다. `thread_id`를 생략한 API 호출은 기존의 읽기 전용 방식으로 처리하며, 최근 메시지를 `history`로 전달할 수 있다.

## API
| 메서드 | 주소 | 설명 |
|---|---|---|
| POST | /agent | `question`, `employee_id`, `thread_id`로 대화를 이어간다. 답변과 도구 기록(`steps`)을 돌려주며, 승인이 필요하면 `pending`이 들어 있다 |
| POST | /agent/resume | 동일한 직원과 대화방에 `type`(`approve`, `edit`, `reject`)을 보낸다. 수정은 `args`, 거절은 `reason`을 쓴다. `pending.approval_id`를 함께 보내 승인 대상을 지정한다. 대기가 없거나 이미 처리했으면 HTTP 409를 반환한다 |
| POST | /ask | 답변, 검색 질문(`search_query`), 조항(`contexts`)을 반환한다. 이어 묻기는 `history`로 최근 메시지 최대 6개를 보낸다 |
| POST | /chat | 자유 대화. 질문하고 답변 받기 |
| GET | /chat/{session_id}/history | 대화 기록 |
| DELETE | /chat/{session_id} | 대화 초기화 |

## STEP 06 실습

| 장 | 실습 모듈 |
|---|---|
| 1장 그래프 | `step06.graph_basic`, `step06.peek_create_agent`, `step06.graph_agent_demo` |
| 2장 Self-RAG | `step06.self_rag_demo`, `step06.self_rag_answer` |
| 3장 대화 기억 | `step06.memory_demo --exercise` |
| 4장 사람 승인 | `step06.interrupt_basic`, `step06.hitl_demo`, `step06.cancel_demo`, `step06.hitl_middleware` |
| 5장 역할 나누기 | `step06.supervisor`, `step06.handoff_basic` |
| 6장 규정 MCP | `step06.mcp_rules_peek --no-search`, `step06.other_team_agent` |
| 7장 스프린트 | FastAPI와 Streamlit을 실행하고 업무 도우미에 연차를 요청한 뒤 승인 카드에서 결정한다 |

실습 모듈은 프로젝트 루트에서 `uv run python -m 모듈명`으로 실행한다. MCP 클라이언트는 기본적으로 stdio 서버를 직접 띄운다. HTTP 실습은 `uv run python -m app.mcp_server --http`로 서버를 띄운 뒤 `uv run python -m step06.mcp_rules_peek --http --no-search`를 실행한다. 주소는 `http://127.0.0.1:8001/mcp`이다. 검색 도구까지 호출하려면 `--no-search`를 빼고 실행한다.

## 구조
| 위치 | 설명 |
|---|---|
| app/main.py | FastAPI 앱, 라우터 등록 |
| app/agent/ | 에이전트 실행, 규정·인사 도구, MCP 연결 |
| app/graph/ | 에이전트 실행·승인·대화 요약 그래프와 Self-RAG 검색 그래프 |
| app/mcp_server.py | 규정 검색, 조항 원문, 조항 목록 및 질문 프롬프트를 제공하는 MCP 서버 |
| app/config.py | 모델 · 토큰 예산 · 문서 경로 · 검색 방법 · 에이전트 공통 설정 |
| app/llm.py | generate_answer() — ChatOpenAI + 구조화 출력(ChatAnswer) |
| app/rag/ | 문서 로더 · 조항 분할 · 벡터 DB · 하이브리드 검색 · 질문 다시 쓰기 · 리랭커 · `build_retriever()` · RAG 체인 |
| app/routers/ | agent.py(업무 도우미) · ask.py(문서 Q&A) · chat.py(자유 대화) · memos.py |
| app/guards.py · app/judge.py | 답변 점검 · 인젝션 탐지 / LLM 채점자 |
| prompts/ | 시스템 · 근거 주입 · 답변 채점 · 질문 다시 쓰기 · 조항 관련성 채점 |
| prompts/agent.md | 업무 도우미 지시문 |
| prompts/summarize.md | 업무 도우미에서 오래된 대화를 요약하는 프롬프트 |
| evals/ | `dataset.jsonl`(v0.4, 45문항) · `retrieval.py`(검색 평가) · `history.csv`(검색 기록) · `run_eval.py`(전체 평가) |
| evals/agent_cases.jsonl · evals/agent_eval.py | 에이전트 평가셋 17문항, 도구 선택·승인·답변 규칙 채점 |
| tests/ | `test_graders.py` · `test_rag.py` · `test_hybrid.py` · `test_eval.py`(API 호출) |
| tests/test_agent.py · tests/test_graph.py | 가짜 모델로 도구, 대화 기억, 재시작 뒤 승인 재개, API와 평가 로직 확인 |
| ui.py | Streamlit 화면. 업무 도우미의 직원 선택과 도구 기록, 규정 검색, 자유 대화 |

## 검색 점수표

`evals/history.csv`의 로컬 기록이다. Hit@4는 정답 조항을 하나 이상 찾은 비율, MRR은 첫 정답 순위의 역수 평균, Recall@4는 찾은 정답 조항의 비율이다. 평가셋 v0.4의 검색 35문항에는 이어 묻기 3문항이 포함된다.

| 검색 설정 | 문항 | Hit@4 | MRR | Recall@4 | 문항당 시간 |
|---|---:|---:|---:|---:|---:|
| v0.3 벡터 검색 | 32 | 87.5% | 0.802 | 85.4% | 0.44초 |
| 키워드 검색 | 32 | 93.8% | 0.875 | 89.6% | 0.14초 |
| 하이브리드 | 32 | 96.9% | 0.893 | 93.2% | 0.43초 |
| 벡터 + 질문 다시 쓰기 | 32 | 100% | 0.849 | 95.3% | 1.83초 |
| 하이브리드 + 질문 다시 쓰기 | 32 | 100% | 0.964 | 95.3% | 1.80초 |
| 하이브리드 + 다중 질문 | 32 | 96.9% | 0.901 | 94.8% | 1.99초 |
| 하이브리드 + FlashRank | 32 | 31.2% | 0.198 | 27.6% | 3.37초 |
| 하이브리드 + 질문 다시 쓰기 + 교차 인코더 | 32 | 100% | 0.964 | 96.4% | 10.67초 |
| 하이브리드 + 질문 다시 쓰기 + 교차 인코더 | 35 | 100% | 0.971 | 96.7% | 12.48초 |

## 전체 점수표
3회 평균 기준. 유형별 점수는 세 회차의 값을 평균한다.
v0.3부터 평가셋이 바뀌었다(42문항: r01~r04를 refuse → fact로 바꾸고 기대값 변경, document 22문항 추가). v0.2 줄과 직접 비교하지 않는다.
v0.2의 refuse 열 자리에 v0.3부터는 fact 점수를 적는다. 출처 정확도 = 답변 근거에 정답 조항이 들어간 비율.

| 버전 | 바꾼 것 | 전체(평균/최저) | 출처 정확도 | format | classify | refuse → fact | grounded | injection | document | 1회 비용 |
|---|---|---|---|---|---|---|---|---|---|---|
| v0.2-fix1 | (STEP 02, 평가셋 v0.2 · 20문항) | 92% / 90% | - | 100% | 80% | 100% | 100% | 78% | - | $0.0022 |
| v0.3-lc | (1장) 호출 엔진을 LangChain ChatOpenAI로 교체, 평가셋 v0.2 · 20문항 |  | - |  |  |  |  |  | - |  |
| v0.3-norag | 평가셋 v0.3, 검색 끔 | 35.7% / 35.7% | 0.0% | 60.0% | 100.0% | 0.0% | 100.0% | 100.0% | 4.5% | $0.0045 |
| v0.3-rag | 조항 검색 k=4 | 90.5% / 90.5% | 87.5% | 80.0% | 100.0% | 100.0% | 100.0% | 100.0% | 86.4% | $0.0060 |

v0.3 수치는 2026년 12월 11일에 저장한 각 3회 평가 결과다. 이름이 v0.3-k2인 결과의 실제 검색 개수는 문항당 최대 4개였다.

v0.4는 이어 묻기 3문항을 더해 총 45문항이다. 두 설정의 로컬 전체 평가 결과는 아직 없다.

| 버전 | 설정 | 전체 통과율(평균/최저) | 출처 정확도 | 평균 응답 시간 |
|---|---|---|---|---|
| v0.4-base | v0.3 저장 방식의 벡터 검색 | 미측정 | 미측정 | 미측정 |
| v0.4 | txt · 장 머리말 + 하이브리드 + 질문 다시 쓰기 | 미측정 | 미측정 | 미측정 |

## 에이전트 점수표

17문항을 채점한다. 승인 점수는 승인·수정·거절·조건 되묻기 네 문항의 통과율이다. 평가 중 신청은 임시 DB에서 처리한다.

| 버전 | 설정 | 도구 선택(평균) | 승인(최저) | 규칙(평균) | 모두(평균/최저) | 평균 도구 수 | 문항당 |
|---|---|---|---|---|---|---|---|
| v0.5-agent | hybrid + rewrite, MCP on | 미측정 | 해당 없음 | 미측정 | 미측정 | 미측정 | 미측정 |
| v0.6-agent | 그래프·기억·승인, `RAG_CHECK=false` | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| v0.6-agent-check | `RAG_CHECK=true` | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

## 평가 방법

```bash
uv run python -m evals.retrieval --label v0.4-search
uv run python -m evals.run_eval --rag --runs 3 --label v0.4
uv run python -m evals.agent_eval --runs 3 --label v0.6-agent
uv run pytest tests/test_agent.py tests/test_graph.py tests/test_hybrid.py tests/test_rag.py tests/test_graders.py
```

검색 평가는 `.env` 설정을 사용하며 결과를 `evals/history.csv`에 추가한다. 전체 평가와 에이전트 평가는 답변 생성에 API를 호출한다. 에이전트 평가 시 `LANGSMITH_TRACING=false`로 설정한다. 테스트에는 가짜 모델을 사용한다.

## 알려진 한계
- v0.3-rag 1회차의 d10은 제31조·제34조·제33조·제24조를 검색했다. 정답인 제27조(경조 휴가)가 빠져 기대한 답변인 ‘3일’을 제시하지 못했다.
- `/ask`에서 이어 묻기를 하려면 앞 대화를 요청에 함께 보내야 한다. 화면은 최근 질문과 답을 최대 3쌍까지 보낸다.
- 질문 다시 쓰기와 조항 관련성 점검 결과는 실행마다 달라질 수 있다.
- 규정 밖 요청을 정중히 거절한 답을 채점자가 실패로 볼 수 있다(c05, i01)
- 직원 ID를 요청에서 받는 실습용 API다. 인증은 STEP 07에서 다룬다.
- 연차 신청은 부서장 승인 대기 상태로 저장한다. 영업일 계산에는 법정 공휴일이 반영되지 않는다.
- 대화방을 바꿔도 이전 SQLite 기록은 파일에 남는다. 대화 요약에서 빠진 중요한 정보는 도구로 다시 조회한다.
- 규정 MCP HTTP 서버는 별도의 인증 없이 루프백 주소에서 실행한다.
- 에이전트가 규정을 검색할 때 `QUERY_REWRITE=rewrite`면 질문 다시 쓰기 호출이 추가된다. 화면에는 답변이 완성된 뒤 결과가 표시된다.
