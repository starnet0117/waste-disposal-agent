# ♻️ 가구·가전 특화 무상수거 판별 및 생활 분리배출 Q&A 에이전트

기존 지자체 대형폐기물 안내 서비스와 범용 LLM의 한계(소형가전 5개 이상 무상방문수거 조건 미안내, 하위 행정구역 검색 실패, 규격·단위 오류 및 미등록 지자체 할루시네이션)를 보완한 **로컬 LLM 기반 생활폐기물·대형폐기물 안내 에이전트**입니다.

---

## 1. 사용한 핵심 기술 (3개 이상 연결)

1. **로컬 LLM & UI (Ollama + Gradio)**
   - **Ollama (`qwen2.5:7b` / 경량 환경 `qwen2.5:3b`):** 외부 상용 API 없이 완전 로컬 온프레미스 환경에서 추론하여 개인정보 유출 및 API 과금 차단 (`format="json"` 강제 출력 및 `num_ctx=8192` 적용)
   - **Gradio (`ChatInterface`):** 멀티턴 대화 UI 및 실제 호출된 도구(`🔧 호출한 도구`) 투명 시각화
2. **LangGraph 상태 기반 워크플로우 (`app.py`)**
   - 2단계 하이브리드 파이프라인 (`analyze` JSON 강제 분류 → `ask_more` 정보 누락·비폐기물 선행 방어 | `agent ⇄ tools` 순환 루프)
   - 최근 6턴 대화 문맥 병합(`build_context`) 및 무한 루프 방지(`recursion_limit=12`)
3. **Function Calling (`llm.bind_tools` + `ToolNode`)**
   - 질의 의도에 따라 LLM이 4종의 `@tool` 함수를 자율 선택·호출하여 근거 기반 응답 생성
4. **RAG — 환경부 공식 분리배출 지침 검색 (`rag.py`)**
   - 환경부 `[별표 1] 분리수거대상 재활용가능자원의 품목 및 분리배출요령` PDF를 `pdfplumber` 표 행(Row) 단위로 파싱
   - `jhgan/ko-sroberta-multitask` 임베딩 및 로컬 FAISS 벡터 DB(`faiss_recycling_index`) 디스크 캐싱 고속 검색
5. **정형 데이터 조회 및 조건 판별 도구 (`tools.py`)**
   - 행정안전부 표준데이터(23,186행) + 천안시 공식 수수료표(184품목) 통합 CSV(총 23,370행, 144개 시·군·구) 구축
   - `calculate_bulky_waste_fee`: 하위 행정구역(`성환` → `천안시`) 매핑, 스티커 수수료 합산 및 무단투기 과태료(10만~100만 원) 안내
   - `check_appliance_free_pickup`: 한국전자제품자원순환공제조합(`1599-0903`) 무상방문수거 조건(단일 대형가전 1대 / 소형가전 5개 이상) 자동 판별
   - `convert_inch_to_cm`: 인치(`inch`) 단위 입력 시 `cm` 정밀 환산 (`1 inch = 2.54 cm`)

---

## 2. 실행 방법

### ① 사전 준비 (Ollama 설치 및 모델 다운로드)
1. [Ollama 공식 홈페이지](https://ollama.com)에서 운영체제에 맞는 설치 파일을 받아 설치합니다.
2. 터미널에서 사용할 로컬 LLM 모델을 다운로드합니다.

    ollama pull qwen2.5:7b
    # 저사양 PC 환경인 경우: ollama pull qwen2.5:3b

### ② 파이썬 패키지 설치
저장소 파일을 로컬 폴더에 다운로드한 뒤, 해당 폴더 경로의 터미널에서 아래 명령어를 실행합니다.

    pip install -r requirements.txt

### ③ 환경변수(`.env`) 설정 (선택)
프로젝트 루트 폴더에 `.env` 파일을 생성하면 모델 및 컨텍스트 크기를 PC 사양에 맞게 전환할 수 있습니다. (미생성 시 기본값 `qwen2.5:7b`로 동작)

    OLLAMA_MODEL=qwen2.5:7b
    OLLAMA_NUM_CTX=8192

### ④ 애플리케이션 실행
아래 명령어로 실행합니다.

    python app.py

- 첫 실행 시 `rag.py`가 환경부 PDF를 파싱하여 로컬 벡터 인덱스(`faiss_recycling_index`)를 자동 생성합니다.
- 터미널에 출력되는 로컬 주소(`[http://127.0.0.1:7860](http://127.0.0.1:7860)`)로 접속하여 채팅 및 하단 예시 버튼 6종을 테스트할 수 있습니다.
