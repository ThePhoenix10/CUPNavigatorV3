import os
import openai
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, ServiceContext
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Load the OpenAI API key from environment variable
openai.api_key = os.getenv("OPENAI_API_KEY")

# Build once at startup for performance
try:
    llm = OpenAI(model="gpt-4o-mini", temperature=0)
    embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    # Load the local workup data (JSON or text directory)
    # Replace "workup_data/" with the folder where your NCCN or diagnostic files are stored
    documents = SimpleDirectoryReader("workup_data").load_data()

    service_context = ServiceContext.from_defaults(llm=llm, embed_model=embed_model)
    index = VectorStoreIndex.from_documents(documents, service_context=service_context)
    query_engine = index.as_query_engine()
except Exception as e:
    query_engine = None
    init_error = str(e)
else:
    init_error = None


def run_workup_agent(query: str):
    """
    Retrieves and generates a diagnostic workup response for a given query.
    Example:
      run_workup_agent("Metastatic breast cancer")
    """
    if query_engine is None:
        return f"Error initializing Workup Agent: {init_error}"

    if not query or not query.strip():
        return "Please provide a diagnostic query."

    try:
        response = query_engine.query(
            f"Provide a detailed NCCN-based diagnostic workup plan for {query}. "
            f"List step-by-step procedures, imaging modalities, and biomarker evaluations."
        )
        return response.response
    except Exception as e:
        return f"Error during query: {str(e)}"
