import os
import json
import openai
from llama_index.core import VectorStoreIndex, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.settings import Settings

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


def run_therapy_agent(query: str) -> str:
    global index, init_error

    if index is None:
        return f"Error initializing Therapy Agent: {init_error}"

    if not query or not query.strip():
        return "Please provide a valid therapy query."

    try:
        # Retrieve first and verify relevance before invoking LLM synthesis.
        # This prevents unrelated/free-text inputs from producing hallucinated recommendations.
        retriever = index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(query)

        best_score = None
        for n in nodes or []:
            s = getattr(n, "score", None)
            if s is None:
                continue
            if best_score is None or s > best_score:
                best_score = s

        # If retrieval is empty or too weak, return no results.
        # (Threshold chosen to work with small guideline corpora.)
        if not nodes or best_score is None or best_score < 0.20:
            return "No results found."

        query_engine = index.as_query_engine(similarity_top_k=3)
        response = query_engine.query(
            f"Based on ASCO or NCCN guidelines, provide therapy recommendations for {query}. "
            f"Summarize targeted, chemo, or immunotherapy options concisely."
        )
        return response.response
    except Exception as e:
        return f"Error during therapy retrieval: {str(e)}"
