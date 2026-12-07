import os
import re
import pdfplumber
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_core.tools import tool
except ImportError:
    def tool(func):
        return func

PDF_PATH = "[별표 1] 분리수거대상 재활용가능자원의 품목 및 분리배출요령(재활용가능자원의 분리수거 등에 관한 지침).pdf"
INDEX_DIR = "faiss_recycling_index"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"  # 노트북 CPU에서도 가볍게 돌아가는 한국어 임베딩 모델


def _clean_cell(text: str | None) -> str:
    """표 셀 내부의 불필요한 줄바꿈과 연속 공백을 깔끔하게 정리합니다."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def load_recycling_documents(pdf_path: str = PDF_PATH) -> list[Document]:
    """
    일반 PyPDFLoader로 읽으면 3단 표의 '품목'과 '배출요령' 줄 순서가 섞이기 때문에,
    pdfplumber로 표의 행(Row) 단위로 추출하고 병합된 상위 품목명을 각 행마다 채워 넣어 청킹합니다.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"근거 PDF 파일을 찾을 수 없습니다: {pdf_path}")

    documents: list[Document] = []
    current_section = "1. 재활용가능자원 품목별 분리배출요령"
    last_category = ""
    last_sub_item = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            for line in page_text.splitlines():
                if re.match(r"^[1-3]\.\s*(재활용가능자원|기타)", line.strip()):
                    current_section = line.strip()

            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    cells = [_clean_cell(c) for c in row]
                    if not any(cells) or cells[0] in ("품목", "구분"):
                        continue

                    if len(cells) >= 4:
                        group_type, cat, sub_item, guide = cells[0], cells[1], cells[2], " ".join(cells[3:])
                        if cat:
                            last_category = f"{group_type} - {cat}" if group_type else cat
                        if sub_item:
                            last_sub_item = sub_item
                    elif len(cells) == 3:
                        cat, sub_item, guide = cells[0], cells[1], cells[2]
                        if cat:
                            last_category = cat
                        if sub_item:
                            last_sub_item = sub_item
                    else:
                        continue

                    if not guide:
                        continue

                    chunk_text = (
                        f"[기준 구분: {current_section}]\n"
                        f"[품목 분류: {last_category} > 세부품목: {last_sub_item}]\n"
                        f"배출요령 및 비해당품목 기준: {guide}"
                    )
                    documents.append(
                        Document(
                            page_content=chunk_text,
                            metadata={
                                "source": "환경부 [별표 1] 분리배출요령",
                                "page": page_idx,
                                "category": last_category,
                                "sub_item": last_sub_item,
                            },
                        )
                    )

    return documents


def get_vectorstore() -> FAISS:
    """
    로컬에 저장된 FAISS 벡터 DB가 있으면 0.2초 만에 바로 로드하고,
    없으면 PDF를 파싱해 인덱스를 생성한 뒤 로컬 폴더에 저장합니다.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(INDEX_DIR):
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    docs = load_recycling_documents(PDF_PATH)
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


VECTORSTORE = get_vectorstore()


@tool
def search_recycling_guidelines(query: str) -> str:
    """
    생활폐기물(플라스틱, 종이, 비닐, 유리, 소형가전, 비해당 일반쓰레기 등)의
    환경부 공식 분리배출 방법과 재활용 가능/불가능(종량제봉투·전용수거함·대형폐기물) 기준을 검색합니다.

    Args:
        query: 버리려는 쓰레기 품목명이나 상태 (예: "라면 국물 묻은 컵라면 용기", "고장 난 전자레인지", "영수증 감열지")
    """
    results = VECTORSTORE.similarity_search_with_score(query, k=3)
    if not results:
        return "환경부 분리배출 가이드라인에서 일치하는 기준을 찾지 못했습니다."

    formatted_chunks = ["[환경부 공식 분리배출 지침(별표 1) 검색 결과]"]
    for idx, (doc, score) in enumerate(results, start=1):
        formatted_chunks.append(
            f"{idx}. (출처: {doc.metadata['source']} {doc.metadata['page']}쪽)\n{doc.page_content}"
        )

    return "\n\n".join(formatted_chunks)




def search_guideline(item: str, detail: str = "") -> str:
    """
    한별님 app.py 연동용 호환 인터페이스:
    품목명(item)과 세부상태(detail)를 받아 환경부 [별표 1] 벡터 DB에서 분리배출 기준을 검색합니다.
    """
    query = f"{item} {detail}".strip()
    if not query:
        return ""
    if hasattr(search_recycling_guidelines, "invoke"):
        return search_recycling_guidelines.invoke({"query": query})
    return search_recycling_guidelines(query)


if __name__ == "__main__":
    test_queries = [
        "라면 국물 묻은 컵라면 용기 어떻게 버려?",
        "고장 난 전자레인지랑 소형가전 버리는 법",
        "택배 보냉상자랑 영수증 재활용 돼?",
    ]
    for q in test_queries:
        print("=" * 60)
        print(f"질문: {q}")
        print(search_recycling_guidelines.invoke({"query": q})
              if hasattr(search_recycling_guidelines, "invoke")
              else search_recycling_guidelines(q))
