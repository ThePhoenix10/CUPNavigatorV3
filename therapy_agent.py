import os
import json
from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# 🔑 Load API key
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

# 📂 Load Therapy Data
with open("therapy_data/therapy.json", "r") as f:
    data = json.load(f)

# Convert JSON → Documents
if isinstance(data, list):
    documents = [Document(text=json.dumps(item)) for item in data]
else:
    documents = [Document(text=json.dumps(data))]

# 🧠 Build RAG Pipeline
embed_model = OpenAIEmbedding(model="text-embedding-3-large")
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
llm = OpenAI(model="gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"])
query_engine = index.as_query_engine(llm=llm)

def get_therapy_result(query: str) -> str:
    """Return therapy recommendation for the given diagnostic or cancer type."""
    if not query.strip():
        return "Please provide a valid cancer type or diagnostic description."
    try:
        response = query_engine.query(f"What are the recommended therapy options for {query}?")
        return str(response)
    except Exception as e:
        return f"⚠️ Error: {str(e)}"
