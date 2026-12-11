import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "Mozilla/5.0 Agentic-RAG-Project")

for _key in ("GROQ_API_KEY", "PINECONE_API_KEY"):
    if not os.getenv(_key):
        raise RuntimeError(f"{_key} is missing. Add it to your .env file.")

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

SOURCE_URL = "https://docs.langchain.com/oss/python/langgraph/agentic-rag"
INDEX_NAME = os.getenv("PINECONE_INDEX", "agentic-rag")
NAMESPACE = "langgraph-agentic-rag"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_llm():
    return ChatGroq(model=GROQ_MODEL, temperature=0)


@lru_cache(maxsize=1)
def get_retriever():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    vectorstore = PineconeVectorStore(
        index=index,
        embedding=get_embeddings(),
        namespace=NAMESPACE,
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})