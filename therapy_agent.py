import os
import json
import openai
from llama_index.core import VectorStoreIndex, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.settings import Settings
from pii_utils import contains_pii

openai.api_key = os.getenv("OPENAI_API_KEY")

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

index = None
init_error = None


def initialize_therapy_agent():
    global index, init_error
    try:
        with open("therapy_data/therapy.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            documents = [Document(text=f"{k}: {v}") for k, v in data.items()]
        elif isinstance(data, list):
            documents = [Document(text=json.dumps(item)) for item in data]
        else:
            documents = [Document(text=str(data))]

        index = VectorStoreIndex.from_documents(documents)
    except Exception as e:
        init_error = str(e)
        index = None


initialize_therapy_agent()


def _normalize_breast_query(query: str) -> str:
    q = (query or "").strip().lower()
    if q == "breast" or q == "breast cancer":
        return "breast cancer"
    return query


def _is_breast_query(query: str) -> bool:
    q = (query or "").lower()
    breast_signals = [
        "breast",
        "breast cancer",
        "mammary",
        "tnbc",
        "triple negative",
        "her2",
        "er+",
        "pr+",
        "estrogen receptor",
        "progesterone receptor",
        "ductal",
        "lobular",
        "luminal",
    ]
    for s in breast_signals:
        if s in q:
            return True
    return False


def _mentions_non_breast_cancer(query: str) -> bool:
    q = (query or "").lower()
    other_site_signals = [
        "neck",
        "head and neck",
        "throat",
        "larynx",
        "orophary",
        "nasophary",
        "oral",
        "tongue",
        "hnscc",
        "lung",
        "nsclc",
        "small cell",
        "colon",
        "colorectal",
        "rectal",
        "gastric",
        "stomach",
        "esophageal",
        "pancreas",
        "pancreatic",
        "liver",
        "hepatocellular",
        "cholangi",
        "biliary",
        "prostate",
        "ovarian",
        "cervical",
        "endometrial",
        "uterine",
        "renal",
        "kidney",
        "bladder",
        "melanoma",
        "glioblastoma",
        "glioma",
        "brain",
        "leukemia",
        "lymphoma",
        "myeloma",
        "sarcoma",
        "thyroid",
    ]
    for s in other_site_signals:
        if s in q:
            return True

    if "cancer" in q and "breast" not in q:
        return True

    return False


def run_therapy_agent(query: str) -> str:
    global index, init_error

    if index is None:
        return f"Error initializing Therapy Agent: {init_error}"

    if not query or not query.strip():
        return "No results found."

    if contains_pii(query):
        return "No records found."

    query = _normalize_breast_query(query)

    if _mentions_non_breast_cancer(query) and not _is_breast_query(query):
        return "Currently Breast Cancer is supported. Work is Inprogress for other cancer types."

    if not _is_breast_query(query):
        return "No results found."

    try:
        retriever = index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(query)

        best_score = None
        for n in nodes or []:
            s = getattr(n, "score", None)
            if s is None:
                continue
            if best_score is None or s > best_score:
                best_score = s

        if not nodes or best_score is None or best_score < 0.30:
            return "No results found."

        query_engine = index.as_query_engine(similarity_top_k=3)
        response = query_engine.query(
            f"Based on ASCO or NCCN guidelines, provide therapy recommendations for {query}. "
            f"Summarize targeted, chemo, or immunotherapy options concisely."
        )
        return response.response

    except Exception:
        return "No results found."
