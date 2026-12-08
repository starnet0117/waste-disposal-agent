# 백엔드 수수료·무상방문수거 판별 및 단위 환산 도구 (작성: 탁재원)
import re
import pandas as pd

# LangGraph / LangChain 연동용 @tool 데코레이터 (미설치 환경에서도 단독 테스트 가능하도록 예외 처리)
try:
    from langchain_core.tools import tool
except ImportError:
    def tool(func):
        return func

# 1. 통합 수수료 데이터 로드 (공공데이터포털 표준데이터 + 천안시 184개 품목 병합본)
CSV_PATH = "전국대형폐기물수거수수료정보표준데이터_천안통합.csv"
DF = pd.read_csv(CSV_PATH, encoding="cp949")
DF["대형폐기물규격"] = DF["대형폐기물규격"].fillna("규격 무관").astype(str)
DF["검색용_통합명"] = (DF["대형폐기물명"].astype(str) + " " + DF["대형폐기물규격"]).str.replace(" ", "")

# 2. 하위 행정구역(읍·면·동·일반구) → 기초자치단체(시·군·구) 매핑 테이블
SUB_REGION_MAP = {
    "성환": ("충청남도", "천안시"),
    "성환읍": ("충청남도", "천안시"),
    "천안": ("충청남도", "천안시"),
    "서북구": ("충청남도", "천안시"),
    "동남구": ("충청남도", "천안시"),
    "세종": ("세종특별자치시", "없음"),
    "세종시": ("세종특별자치시", "없음"),
    "세종특별자치시": ("세종특별자치시", "없음"),
}

# 3. 실생활 표기 흔들림 보정용 동의어 사전 (예: 전자레인지 ↔ 전자렌지)
SYNONYM_MAP = {
    "전자레인지": "전자렌지",
    "TV": "텔레비전",
    "티비": "텔레비전",
    "컴퓨터책상": "컴퓨터책상",
    "비키니옷장": "비키니옷장",
    "밥상": "교자상",
    "행거": "옷걸이",
    "매트": "매트리스",
}

# 4. 폐가전 무상방문수거(1599-0903) 판별 기준 키워드
# - 단일 대형가전: 원형 훼손이 없으면 1개만 배출해도 0원 무상방문수거 가능
SINGLE_FREE_LARGE_APPLIANCES = {
    "냉장고", "세탁기", "건조기", "에어컨", "텔레비전", "TV", "전기오븐",
    "식기세척기", "식기건조기", "러닝머신", "복사기", "정수기", "김치냉장고"
}

# - 소형가전: 5개 이상 한꺼번에 배출 시 무상방문수거(0원), 1~4개는 전용수거함 또는 유료 스티커 대상
SMALL_APPLIANCES = {
    "전자렌지", "전자레인지", "선풍기", "청소기", "가습기", "전기밥솥",
    "노트북", "모니터", "프린터", "컴퓨터기기", "본체", "키보드",
    "드라이기", "헤어드라이어", "토스트기", "믹서기", "녹즙기",
    "오디오", "스피커", "DVD", "전화기", "탈수기", "공기청정기", "난로"
}


def normalize_region(region_text: str) -> tuple[str | None, str | None, str | None]:
    """
    사용자가 입력한 지역명을 (시도명, 시군구명, 안내메시지) 형태로 정규화합니다.
    - 중복 구 이름(강서구, 남구, 동구, 북구, 서구, 중구)은 시·도를 되묻도록 처리합니다.
    - 미등록 지자체는 환각 방지를 위해 명확한 안내 메시지를 반환합니다.
    """
    cleaned = region_text.strip()
    if not cleaned:
        return None, None, "거주하시는 시·군·구 이름을 알려주세요. (예: 천안시 성환읍, 경기도 오산시)"

    for key, (sido, sigungu) in SUB_REGION_MAP.items():
        if key in cleaned:
            return sido, sigungu, None

    tokens = cleaned.replace(",", " ").split()
    sido_candidates = DF["시도명"].unique().tolist()
    matched_sido = next((s for s in sido_candidates if any(t in s or s.startswith(t) for t in tokens)), None)

    target_df = DF if matched_sido is None else DF[DF["시도명"] == matched_sido]
    sigungu_candidates = target_df["시군구명"].unique().tolist()

    matched_sigungus = []
    for sg in sigungu_candidates:
        if sg == "없음":
            continue
        short_sg = sg[:-1] if len(sg) >= 3 and sg[-1] in ("시", "군", "구") else sg
        if any(t == sg or t == short_sg or sg in t for t in tokens):
            matched_sigungus.append(sg)

    matched_sigungus = sorted(list(set(matched_sigungus)))

    if len(matched_sigungus) == 1:
        sg = matched_sigungus[0]
        sidos_for_sg = target_df[target_df["시군구명"] == sg]["시도명"].unique().tolist()
        if len(sidos_for_sg) > 1:
            return None, None, f"'{sg}'는 여러 지역({', '.join(sidos_for_sg)})에 있습니다. 시·도명까지 함께 알려주세요."
        return sidos_for_sg[0], sg, None

    return None, None, (
        f"입력하신 '{region_text}' 지역은 현재 전국 표준데이터에 등록되어 있지 않거나 확인이 어렵습니다. "
        "지자체마다 수수료가 다르므로 관할 시·군·구청 홈페이지의 대형폐기물 배출 안내를 확인해 주세요."
    )


def _parse_item_query(raw_item: str) -> tuple[str, int]:
    """'일반의자 2개' 같은 문자열에서 품목 키워드와 수량을 분리합니다."""
    text = raw_item.strip()
    qty = 1
    qty_match = re.search(r"(\d+)\s*(개|대|장|쪽|세트|점)?$", text)
    if qty_match:
        qty = int(qty_match.group(1))
        text = text[:qty_match.start()].strip()

    compact = text.replace(" ", "")
    for src, dst in SYNONYM_MAP.items():
        compact = compact.replace(src, dst)
    return compact, qty


def _classify_appliance_type(keyword: str, item_name: str = "") -> str:
    """품목이 단일 무상수거 대형가전인지, 다량(5개) 기준 소형가전인지, 일반 대형폐기물인지 판별합니다."""
    target = f"{keyword} {item_name}".replace(" ", "")
    for kw in SINGLE_FREE_LARGE_APPLIANCES:
        if kw in target:
            return "LARGE_APPLIANCE"
    for kw in SMALL_APPLIANCES:
        if kw in target:
            return "SMALL_APPLIANCE"
    return "GENERAL_BULKY"


@tool
def check_appliance_free_pickup(appliance_items: str) -> str:
    """
    폐가전제품의 품목과 개수를 입력받아 환경부·한국전자제품자원순환공제조합(1599-0903)
    무상방문수거(0원) 가능 여부(단일 대형가전 1개 이상 / 소형가전 5개 이상 조건)를 판별합니다.

    Args:
        appliance_items: 쉼표(,)로 구분된 폐가전 품목 및 수량 (예: "전자레인지 1개, 선풍기 2개" 또는 "냉장고 1대")
    """
    raw_items = [x.strip() for x in appliance_items.split(",") if x.strip()]
    if not raw_items:
        return "무상방문수거 여부를 확인할 폐가전 품목과 개수를 입력해 주세요."

    large_list = []
    small_list = []
    small_total_qty = 0

    for raw in raw_items:
        kw, qty = _parse_item_query(raw)
        atype = _classify_appliance_type(kw)
        if atype == "LARGE_APPLIANCE":
            large_list.append(f"{raw}({qty}대)")
        elif atype == "SMALL_APPLIANCE":
            small_list.append(f"{raw}({qty}개)")
            small_total_qty += qty

    lines = ["[폐가전 무상방문수거(1599-0903) 조건 판별 결과]"]
    if large_list:
        lines.append(
            f"- 단일 대형가전 ({', '.join(large_list)}): 원형 훼손(컴프레서·모터 탈거 등)이 없으면 **1대만 배출해도 0원 무상방문수거**가 가능합니다."
        )
    if small_list:
        if small_total_qty >= 5:
            lines.append(
                f"- 소형가전 ({', '.join(small_list)} / 총 {small_total_qty}개): **5개 이상 다량 배출 조건을 충족하여 0원 무상방문수거** 신청이 가능합니다."
            )
        else:
            remain = 5 - small_total_qty
            lines.append(
                f"- 소형가전 ({', '.join(small_list)} / 총 {small_total_qty}개): 소형가전은 **5개 이상 한꺼번에 배출할 때만 무상방문수거가 가능**합니다. "
                f"(현재 {remain}개 부족 → ① 주민센터·아파트 소형가전 전용수거함 무료 배출 또는 ② 지자체 대형폐기물 스티커 부착 배출 필요)"
            )
    if large_list or (small_list and small_total_qty >= 5):
        lines.append("▶ 예약 안내: 한국전자제품자원순환공제조합(1599-0903 또는 e-순환거버넌스 홈페이지)에서 0원 방문수거 예약이 가능합니다.")
    if not large_list and not small_list:
        lines.append("- 입력하신 품목은 폐가전 무상방문수거 대상이 아닌 일반 대형폐기물(가구 등)입니다. 지자체 스티커 수수료를 조회해 주세요.")

    return "\n".join(lines)


@tool
def calculate_bulky_waste_fee(region: str, item_names: str) -> str:
    """
    거주 지역(시·군·구 또는 읍·면·동)과 폐기할 가구·가전 대형폐기물 품목 목록을 받아
    1) 해당 지자체의 공식 스티커 수수료 조회·합산,
    2) 폐가전 무상방문수거(단일 대형가전 / 소형가전 5개 이상 기준) 자동 판별,
    3) 무단투기 과태료 기준을 통합 안내합니다.

    Args:
        region: 거주 지역 (예: "성환", "충청남도 천안시", "경기도 오산시")
        item_names: 쉼표(,)로 구분된 가구·가전 폐기물 목록 (예: "일반의자, 전자레인지")
    """
    sido, sigungu, error_msg = normalize_region(region)
    if error_msg:
        return error_msg

    region_label = sido if sigungu == "없음" else f"{sido} {sigungu}"
    region_df = DF[(DF["시도명"] == sido) & (DF["시군구명"] == sigungu)]

    raw_items = [x.strip() for x in item_names.split(",") if x.strip()]
    if not raw_items:
        return "수수료를 계산할 가구·가전 폐기물 품목명을 입력해 주세요. (예: 일반의자, 전자레인지)"

    parsed_entries = []
    small_appliance_total_qty = 0
    has_large_appliance = False

    for raw in raw_items:
        keyword, qty = _parse_item_query(raw)
        matches = region_df[region_df["검색용_통합명"].str.contains(re.escape(keyword), case=False, na=False)]
        sample_name = matches.iloc[0]["대형폐기물명"] if not matches.empty else ""
        atype = _classify_appliance_type(keyword, sample_name)
        if atype == "SMALL_APPLIANCE":
            small_appliance_total_qty += qty
        elif atype == "LARGE_APPLIANCE":
            has_large_appliance = True
        parsed_entries.append((raw, keyword, qty, matches, atype))

    is_small_free_eligible = small_appliance_total_qty >= 5

    total_sticker_fee = 0
    lines = [f"[{region_label} 가구·가전 대형폐기물 수수료 및 무상수거 판별 결과]"]

    for raw, keyword, qty, matches, atype in parsed_entries:
        if matches.empty:
            lines.append(f"- {raw}: '{region_label}' 기준표에서 일치하는 품목을 찾지 못했습니다. (규격이나 정확한 품목명을 확인해 주세요)")
            continue

        if len(matches) == 1:
            row = matches.iloc[0]
            unit_fee = int(row["수수료"])
            fee = unit_fee * qty

            if atype == "LARGE_APPLIANCE":
                lines.append(
                    f"- {row['대형폐기물명']} ({row['대형폐기물규격']}) × {qty}대: **0원 (폐가전 무상방문수거 1599-0903 대상)** "
                    f"(※ 원형 훼손 시 지자체 스티커 {fee:,}원 부과)"
                )
            elif atype == "SMALL_APPLIANCE" and is_small_free_eligible:
                lines.append(
                    f"- {row['대형폐기물명']} ({row['대형폐기물규격']}) × {qty}개: **0원 (소형가전 {small_appliance_total_qty}개 다량배출 무상방문수거 대상)**"
                )
            elif atype == "SMALL_APPLIANCE":
                total_sticker_fee += fee
                lines.append(
                    f"- {row['대형폐기물명']} ({row['대형폐기물규격']}) × {qty}개: 스티커 배출 시 **{fee:,}원** "
                    f"(※ 소형가전 총 {small_appliance_total_qty}개로 5개 미만이라 무상방문수거 불가 → 전용수거함 무료 배출 또는 스티커 부착)"
                )
            else:
                total_sticker_fee += fee
                status = "무료(무상수거 대상)" if row["유무료여부"] == "무료" or fee == 0 else f"**{fee:,}원**"
                lines.append(f"- {row['대형폐기물명']} ({row['대형폐기물규격']}) × {qty}개: {status}")
        else:
            min_row = matches.sort_values("수수료").iloc[0]
            min_fee = int(min_row["수수료"]) * qty
            spec_details = ", ".join(
                f"{r['대형폐기물규격']}({int(r['수수료']):,}원)" for _, r in matches.iterrows()
            )
            if atype == "LARGE_APPLIANCE":
                lines.append(
                    f"- {raw} × {qty}대: **0원 (단일 대형가전 무상방문수거 대상)** / 원형 훼손 시 규격별 스티커 [{spec_details}]"
                )
            else:
                total_sticker_fee += min_fee
                lines.append(
                    f"- {raw} × {qty}개: 규격에 따라 다름 → [{spec_details}] (최소 기준 {min_fee:,}원 반영)"
                )

    lines.append(f"\n▶ 지자체 대형폐기물 스티커 예상 합계: **{total_sticker_fee:,}원**")
    if small_appliance_total_qty > 0 and not is_small_free_eligible:
        lines.append(
            f"▶ 폐가전 절약 팁: 현재 소형가전이 총 {small_appliance_total_qty}개입니다. "
            f"다른 소형가전 {5 - small_appliance_total_qty}개를 추가해 5개 이상 모으면 1599-0903 무상방문수거(0원)로 스티커 비용을 아낄 수 있습니다."
        )
    elif has_large_appliance or is_small_free_eligible:
        lines.append("▶ 무상방문수거 예약: 한국전자제품자원순환공제조합(1599-0903 또는 e-순환거버넌스)에서 0원 방문수거 신청이 가능합니다.")

    lines.append(
        "▶ 무단투기 과태료 안내: 스티커 미부착 또는 불법 투기 시 "
        "폐기물관리법 제68조에 따라 10만 원 이상 100만 원 이하의 과태료가 부과됩니다."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print("--- 테스트 1: 메인 시나리오 (성환 거주 홍길동 - 의자 1개 + 전자레인지 1개) ---")
    print(calculate_bulky_waste_fee.invoke({"region": "성환", "item_names": "일반의자, 전자레인지"})
          if hasattr(calculate_bulky_waste_fee, "invoke")
          else calculate_bulky_waste_fee("성환", "일반의자, 전자레인지"))

    print("\n--- 테스트 2: 소형가전 5개 이상 다량 배출 시 무상수거 전환 테스트 ---")
    print(calculate_bulky_waste_fee.invoke({"region": "성환", "item_names": "전자레인지 1개, 선풍기 2개, 청소기 1개, 전기밥솥 1개"})
          if hasattr(calculate_bulky_waste_fee, "invoke")
          else calculate_bulky_waste_fee("성환", "전자레인지 1개, 선풍기 2개, 청소기 1개, 전기밥솥 1개"))

    print("\n--- 테스트 3: 대형가전 단일 0원 무상수거 + 미등록 지역 예외 ---")
    print(calculate_bulky_waste_fee.invoke({"region": "성환", "item_names": "냉장고 1대"})
          if hasattr(calculate_bulky_waste_fee, "invoke")
          else calculate_bulky_waste_fee("성환", "냉장고 1대"))
    print()
    print(calculate_bulky_waste_fee.invoke({"region": "제주시", "item_names": "책상"})
          if hasattr(calculate_bulky_waste_fee, "invoke")
          else calculate_bulky_waste_fee("제주시", "책상"))

@tool
def convert_inch_to_cm(inch: float) -> str:
    """인치 값을 cm로 환산합니다. (예: 14 -> 35.6cm)"""
    return f"{inch}인치 = {round(inch * 2.54, 1)}cm"
