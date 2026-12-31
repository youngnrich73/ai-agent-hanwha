# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

사내 규정 도우미 챗봇. FastAPI 서버(`app/`) + Streamlit 화면(`ui.py`). 패키지 관리는 `uv`, Python 3.13.

## 명령
- 서버: `uv run uvicorn app.main:app --reload` / 화면: `uv run streamlit run ui.py` (서버를 먼저 띄운다)
- 평가: `uv run python -m evals.run_eval --runs 3 --label 이름` — 실제 LLM을 호출하므로 비용이 든다
- `uv run pytest`: `tests/test_eval.py`가 실제 LLM을 호출한다. 비용이 들므로 사용자가 요청할 때만 전체를 돌리고, 평소에는 `tests/test_graders.py`만 돌린다
- Windows 콘솔에서 한글이 깨지면 `PYTHONUTF8=1`을 앞에 붙인다. `step03` 스크립트는 `python -m step03.이름`으로 프로젝트 루트에서 실행한다
- `.env`에는 API 키가 있다. 읽거나 출력하지 않는다. 필요한 변수는 `.env.example` 참고

## 구조의 비자명한 점
- 요청 흐름: `app/routers/chat.py`가 검증(`models.py`) → 대화 로드(`conversation.py`/`storage.py`) → 토큰 예산으로 자르기(`history.py`) → LLM(`llm.py`, 구조화 출력 `schemas.ChatAnswer`) → 점검(`guards.py`) → 저장 순으로 처리한다
- 서버는 대화를 메모리에 두지 않는다. 요청마다 `data/conversations/{session_id}.json`을 읽고 쓴다
- 시스템 프롬프트는 `prompts/system.md`(`{{company}}` 자리 치환), 근거 주입용은 `prompts/grounded.md`, 채점자는 `prompts/judge.md`. 프롬프트를 바꾸면 평가 점수가 달라지므로 README의 점수표에 한 줄 추가한다
- 규정 본문(RAG)은 아직 `/chat` 흐름에 연결되어 있지 않다. 평가(`evals/run_eval.py`의 `build_messages`)에서만 `grounded.md`로 규정을 넣는다
- 문서 로더는 `app/rag/loader.py`의 `load_document()`가 확장자로 고른다 (txt·md·pdf·hwp·docx). 새 형식은 `app/rag/`에 로더를 만들고 여기에 연결한다
- `step01`~`step03`, `streamlit_lab`은 단계별 실습 코드다. 실제 서비스 코드는 `app/`이다 (`step02/cost.py`는 `app/cost.py`와 별개)
- `.venv`는 파일 수가 매우 많으므로 검색·Glob에서 제외한다

## 규칙
- 모델·추론 강도·토큰 한도는 코드에 박지 않고 `.env`(`MODEL_NAME`, `REASONING_EFFORT`, `MAX_OUTPUT_TOKENS`, `HISTORY_TOKEN_BUDGET`)로 바꾼다. 기본 모델은 `gpt-6-luna`
- 사용자 대상 문구와 프롬프트는 존댓말, 코드 주석과 로그는 한국어로 쓴다
- 이 폴더는 git 저장소가 아니다
