---
name: run-eval
description: 사내 규정 도우미의 평가 세트를 돌려 점수표 한 줄을 만든다. 프롬프트나 모델을 바꾼 뒤 효과를 확인할 때 쓴다.
disable-model-invocation: true
---

평가는 실제 LLM을 호출해 비용이 든다. 인자 `$ARGUMENTS`를 버전 이름(label)으로 쓴다. 비어 있으면 사용자에게 label을 묻는다.

1. `uv run python -m evals.run_eval --runs 3 --label $ARGUMENTS`를 프로젝트 루트에서 실행한다 (한글이 깨지면 `PYTHONUTF8=1`을 앞에 붙인다).
2. 결과에서 전체(평균/최저), 유형별(format, classify, refuse, grounded, injection) 점수, 1회 비용을 읽는다.
3. README의 v0.2 점수표와 같은 형식으로 한 줄을 만들어 보여 준다. "바꾼 것" 칸은 사용자에게 확인해 채운다.
4. 직전 버전 대비 떨어진 유형이 있으면 눈에 띄게 알린다. README는 사용자가 승인한 뒤에만 고친다.
