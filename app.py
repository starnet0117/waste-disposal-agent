import os
import json
import re
import gradio as gr
from dotenv import load_dotenv
from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

# [팀원 모듈] RAG 도구(rag.py) + 수수료·무상수거 도구(tools.py) - 둘 다 @tool 로 선언되어 있음
from rag import search_recycling_guidelines
from tools import calculate_bulky_waste_fee, check_appliance_free_pickup, convert_inch_to_cm

# .env 파일 로드 (LLM 생성보다 먼저 호출되어야 함)
load_dotenv()


# ============================================================
# 1. LLM 설정 - 과제 조건: Ollama 로컬 LLM (Qwen 2.5 / EXAONE 3.5)
#    .env 에서 OLLAMA_MODEL 만 바꿔 PC 사양에 맞게 전환
#    (집: qwen2.5:7b / 학교: qwen2.5:3b)
# ============================================================
from langchain_ollama import ChatOllama


def make_llm(json_mode: bool = False):
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),  # 기본값이 작으면 프롬프트·도구 결과가 잘림
        format="json" if json_mode else None,               # 분류기는 JSON 출력 강제
    )


llm = make_llm()                    # 일반 호출용
classifier_llm = make_llm(True)     # 분류 노드 전용 (JSON 강제)

# [Function Calling] 모델이 상황에 맞는 도구를 스스로 골라 호출하도록 도구를 바인딩
TOOLS = [search_recycling_guidelines, calculate_bulky_waste_fee, check_appliance_free_pickup, convert_inch_to_cm]
llm_with_tools = llm.bind_tools(TOOLS)


# 1.1 내용 반환 타입 획일화
def to_text(content) -> str:
    """LLM 응답 content가 str이든 list든 문자열로 통일"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


# 1.2 문맥 파악을 위한 history 결합
def build_context(message: str, history) -> str:
    """Gradio history(이전 대화 기록)와 현재 메시지를 하나의 문맥 문자열로 결합"""
    lines = []
    if history:
        for turn in history[-6:]:
            if isinstance(turn, dict):
                role = "사용자" if turn.get("role") == "user" else "에이전트"
                text = to_text(turn.get("content", ""))
                if text:
                    lines.append(f"{role}: {text}")
            elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
                if turn[0]:
                    lines.append(f"사용자: {turn[0]}")
                if turn[1]:
                    lines.append(f"에이전트: {turn[1]}")
    lines.append(f"사용자(최신 발화): {message}")
    return "\n".join(lines)


# ============================================================
# 2. LangGraph 상태(State) 정의
# ============================================================
class WasteState(TypedDict):
    conversation: str
    status: str       # "missing" (정보 부족), "invalid" (폐기물 아님), "ready" (안내 가능)
    category: str     # "recycle" / "general" / "bulky_or_special"
    region: str       # 거주 지역 (미언급 시 "")
    item: str
    detail: str
    ask_message: str
    messages: Annotated[list, add_messages]   # 에이전트 루프(도구 호출 기록)용 메시지 목록


# ============================================================
# 3. [노드 1] LLM 기반 입력 분석 및 분기 판단
# ============================================================
def analyze_input_node(state: WasteState):
    prompt = f"""
너는 한국 분리배출 및 대형폐기물·무상수거 판별 분류기다.
[대화 내역] 전체(이전 대화의 품목·크기 + 최신 발화의 지역 등)를 하나로 합쳐서 판단하고, 반드시 JSON 객체 하나만 출력해라.

[대화 내역]
{state.get('conversation', '')}

[핵심 규칙]
1. 다중 턴 합산: 이전 턴에서 품목/크기를 말하고 최신 발화에서 지역만 말했다면(예: "성환 살아"), 두 정보를 반드시 합쳐서 판단해라.
2. region 추출: 대화 내역에 사용자가 직접 말한 지역명(시·군·구·읍·면·동)이 있을 때만 적어라. 없으면 반드시 ""로 두어라.
3. invalid: 눈, 낙엽, 흙, 사람, 반려동물 등 가정 생활폐기물이 아닌 대상 -> status="invalid", category="none"
4. ready (즉시 통과):
   - 단일 대형가전(냉장고·세탁기·TV·에어컨) 또는 소형가전 5개 이상 -> 지역 없어도 status="ready", category="bulky_or_special".
   - 크기 불필요 품목(의자, 전자레인지, 선풍기, 청소기, 밥솥, 노트북, 모니터) + 수량 + region이 모두 있으면 -> status="ready", category="bulky_or_special".
   - 가구(책상, 침대, 식탁, 소파) + 크기(cm 또는 인치) + region이 대화 전체에서 모두 확인되면 -> status="ready", category="bulky_or_special".
   - 재활용품(페트병, 종이박스, 물 아이스팩) -> status="ready", category="recycle".
   - 일반/전용수거함(젤 아이스팩, 치킨뼈, 건전지, 형광등) -> status="ready", category="general".
5. missing (되묻기):
   - 가구에 크기가 없으면 크기 질문. 인치로 말했으면 크기는 충족된 것으로 본다.
   - 가구 또는 소형가전(1~4개)인데 대화 전체에 region이 없으면 status="missing"으로 두고 거주 지역(시·군·구)을 물어봐라.

[출력 예시]
입력:
사용자: 책상 버릴 건데 크기가 14인치쯤 돼
에이전트: 인치 크기는 제가 cm로 환산해 드릴게요. 수수료는 지자체마다 달라서 거주 지역(시·군·구)을 알려주시겠어요?
사용자(최신 발화): 성환 살아
출력: {{"status": "ready", "category": "bulky_or_special", "region": "성환", "item": "책상 1개", "detail": "크기 14인치(cm 환산 필요)", "ask_message": ""}}

입력: "책상 버릴 건데 크기가 14인치쯤 돼"
출력: {{"status": "missing", "category": "none", "region": "", "item": "책상 1개", "detail": "크기 14인치", "ask_message": "인치 크기는 제가 cm로 환산해 드릴게요. 수수료는 지자체마다 달라서 거주 지역(시·군·구)을 알려주시겠어요?"}}

입력: "집 앞에 쌓인 눈이랑 낙엽도 종량제 봉투에 버려야 돼?"
출력: {{"status": "invalid", "category": "none", "region": "", "item": "눈, 낙엽", "detail": "자연물/공공청소", "ask_message": "눈과 낙엽 같은 자연물은 가정 생활폐기물 안내 대상이 아닙니다. 관할 지자체 청소행정과나 아파트 관리사무소에 문의해 주세요."}}
"""
    res = classifier_llm.invoke(prompt)
    raw = to_text(res.content).strip()

    # JSON 블록만 안전하게 추출
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    json_str = match.group(0) if match else raw

    try:
        data = json.loads(json_str)
    except Exception:
        data = {
            "status": "missing",
            "category": "none",
            "region": "",
            "item": "",
            "detail": "",
            "ask_message": "버리시려는 물건의 이름과 수량(또는 가로 크기 cm, 거주 지역)을 조금만 더 자세히 알려주시겠어요?"
        }

    # [소형 모델 오작동 방지 안전장치] 크기 불필요 품목 + 지역/단일대형가전 조건 충족 시 강제 ready
    item_str = str(data.get("item", ""))
    region_str = str(data.get("region", "")).strip()
    no_size_items = ["의자", "전자레인지", "선풍기", "청소기", "밥솥", "냉장고", "세탁기", "TV", "노트북", "모니터"]
    free_large_items = ["냉장고", "세탁기", "TV", "에어컨"]

    if data.get("status") == "missing":
        if any(k in item_str for k in free_large_items):
            data["status"] = "ready"
            data["category"] = "bulky_or_special"
        elif region_str and any(k in item_str for k in no_size_items) and "책상" not in item_str:
            data["status"] = "ready"
            data["category"] = "bulky_or_special"
        elif region_str and item_str and re.search(r"\d+\s*(?:cm|인치|inch)", state.get("conversation", ""), re.IGNORECASE):
            data["status"] = "ready"
            data["category"] = "bulky_or_special"

    print(
        f"[분류 로그] status={data.get('status')} | category={data.get('category')} | "
        f"region={data.get('region')} | item={data.get('item')} | detail={data.get('detail')}"
    )

    return {
        "status": data.get("status", "missing"),
        "category": data.get("category", "none"),
        "region": data.get("region", ""),
        "item": data.get("item", ""),
        "detail": data.get("detail", ""),
        "ask_message": data.get("ask_message", "")
    }


# ============================================================
# 4. [갈림길] 분석 결과에 따라 분기 (정보 부족 -> 되묻기 / 충분 -> 도구 호출 에이전트)
# ============================================================
def route_next(state: WasteState) -> Literal["ask_more", "agent"]:
    if state["status"] != "ready":
        return "ask_more"
    return "agent"


# ============================================================
# 5. 노드: 되묻기 / 에이전트(Function Calling) / 도구 실행
# ============================================================
def ask_more_node(state: WasteState):
    return {"messages": [AIMessage(content=state["ask_message"])]}


AGENT_SYSTEM_PROMPT = (
    "너는 한국 분리배출·대형폐기물 안내 에이전트다. 답변 전에 반드시 아래 규칙대로 도구를 호출해 근거를 확인해라.\n"
    "- 재활용품·일반쓰레기·전용수거함(분류가 recycle 또는 general): search_recycling_guidelines(query) 호출.\n"
    "- 가구·가전(분류가 bulky_or_special):\n"
    "  * 사용자가 발화에서 직접 '인치' 또는 'inch' 단위를 언급했을 때만 convert_inch_to_cm(inch)를 호출한다. 이미 'cm'로 말했으면 절대 호출하지 마라.\n"
    "  * 지역(region)이 있으면 calculate_bulky_waste_fee(region, item_names)를 호출한다. (item_names에는 크기 없이 '책상 1개'처럼 품목명과 수량만 입력)\n"
    "  * 지역이 없고 가전제품(냉장고, 세탁기, TV, 소형가전 등)일 때만 check_appliance_free_pickup(appliance_items)를 호출한다.\n"
    "규칙:\n"
    "1) convert_inch_to_cm을 호출한 경우에만 환산 결과(예: '14인치 = 35.6cm')를 알려주고 cm 단위로 다시 확인해 달라고 안내해라. 처음부터 cm로 말한 경우 크기 평가('큰 규격이다', '작은 규격이다')는 절대 하지 마라.\n"
    "2) 도구 결과에 '등록되어 있지 않거나'라는 안내가 나오면, 해당 안내만 전달하고 품목 크기나 수수료에 대한 사족은 절대 붙이지 마라.\n"
    "3) 무상방문수거 대상일 경우 예약처(한국전자제품자원순환공제조합 1599-0903 또는 e-순환거버넌스)를 반드시 안내해라."
)


def agent_node(state: WasteState):
    msgs = state.get("messages", [])
    new_msgs = []

    if not msgs:  # 첫 진입: 분류 결과를 에이전트에게 전달
        new_msgs = [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"[분류 결과] 품목: {state['item']} / 상세: {state['detail']} / "
                f"지역: {state['region'] or '미지정'} / 분류: {state['category']}\n\n"
                f"[대화 내역]\n{state['conversation']}"
            )),
        ]
        msgs = new_msgs

    resp = llm_with_tools.invoke(msgs)

    called = [c["name"] for c in (getattr(resp, "tool_calls", None) or [])]
    print(f"[에이전트] 도구 호출: {called if called else '없음 (최종 답변)'}")

    return {"messages": new_msgs + [resp]}


def route_after_agent(state: WasteState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


# ============================================================
# 6. 그래프 조립
#    analyze -> (ask_more -> END)
#            -> agent <-> tools -> END
# ============================================================
workflow = StateGraph(WasteState)
workflow.add_node("analyze", analyze_input_node)
workflow.add_node("ask_more", ask_more_node)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(TOOLS))

workflow.set_entry_point("analyze")
workflow.add_conditional_edges("analyze", route_next, {
    "ask_more": "ask_more",
    "agent": "agent",
})
workflow.add_conditional_edges("agent", route_after_agent, {
    "tools": "tools",
    END: END,
})
workflow.add_edge("tools", "agent")
workflow.add_edge("ask_more", END)

app_graph = workflow.compile()


# ============================================================
# 7. Gradio 채팅창 연결
# ============================================================
def used_tools(messages) -> list:
    names = [m.name for m in messages if isinstance(m, ToolMessage) and getattr(m, "name", None)]
    return list(dict.fromkeys(names))  # 중복 제거, 순서 유지


def chat_fn(message, history):
    try:
        res = app_graph.invoke(
            {
                "conversation": build_context(message, history),
                "status": "",
                "category": "",
                "region": "",
                "item": "",
                "detail": "",
                "ask_message": "",
                "messages": [],
            },
            config={"recursion_limit": 12},
        )
        msgs = res["messages"]
        answer = to_text(msgs[-1].content).strip()

        if not answer:  # 모델이 빈 답변을 낸 경우 마지막 도구 결과로 대체
            tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
            answer = to_text(tool_msgs[-1].content) if tool_msgs else "답변을 만들지 못했어요. 다시 시도해 주세요."

        tools_used = used_tools(msgs)
        if tools_used:
            answer += "\n\n---\n🔧 호출한 도구: " + ", ".join(f"`{t}`" for t in tools_used)
        return answer
    except Exception as e:
        if "503" in str(e) or "UNAVAILABLE" in str(e):
            return "⏳ 지금 AI 서버에 요청이 몰려 있어요. 3초 후 다시 시도해 주세요."
        return f"⚠️ 오류가 발생했어요: {e}"


demo = gr.ChatInterface(
    fn=chat_fn,
    title="♻️ 가구·가전 특화 무상수거 판별 및 생활 분리배출 에이전트",
    examples=[
        "나 성환 사는데 일반의자 1개랑 고장 난 전자레인지 1개 버릴래",
        "냉장고 1대 버리고 싶어",
        "성환 사는데 전자레인지 1개, 선풍기 2개, 청소기 1개, 전기밥솥 1개 버릴래",
        "책상 버릴 건데 크기가 14인치쯤 돼",
        "제주시 사는데 책상 120cm 버릴래",
        "집 앞에 쌓인 눈이랑 낙엽도 종량제 봉투에 버려야 돼?"
    ]
)

if __name__ == "__main__":
    demo.launch()
