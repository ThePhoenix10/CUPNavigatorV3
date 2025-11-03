import os
import json
import openai
from llama_index.core import VectorStoreIndex, Document, StorageContext, load_index_from_storage
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.settings import Settings

# ✅ Load OpenAI key securely
openai.api_key = os.getenv("OPENAI_API_KEY")

# ✅ Configure new-style settings
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# ✅ Initialize global index variable
index = None
init_error = None

def initialize_workup_agent():
    """Initializes the index from JSON file at startup."""
    global index, init_error
    try:
        # Load JSON data (e.g., NCCN or diagnostic knowledge)
        with open("therapy_data/therapy.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert each key-value pair to a Document
        documents = [Document(text=f"{k}: {v}") for k, v in data.items()]

        # Build the vector index
        index = VectorStoreIndex.from_documents(documents)
    except Exception as e:
        init_error = str(e)
        index = None

# Initialize at import
initialize_workup_agent()


def run_workup_agent(query: str):
    """Answers diagnostic workup queries."""
    global index, init_error

    if index is None:
        return f"Error initializing Workup Agent: {init_error}"

    if not query or not query.strip():
        return "Please provide a valid diagnostic query."

    try:
        query_engine = index.as_query_engine(similarity_top_k=3)
        response = query_engine.query(
            f"Provide a concise NCCN-based diagnostic workup plan for {query}. "
            f"List key steps, imaging modalities, and biomarker testing if relevant."
        )
        return response.response
    except Exception as e:
        return f"Error during query: {str(e)}"
