import os
import time

from langchain_community.document_loaders import WebBaseLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from config import INDEX_NAME, NAMESPACE, SOURCE_URL, get_embeddings


def main():
    # 1. Load the web document
    loader = WebBaseLoader(
        web_paths=(SOURCE_URL,),
        requests_kwargs={"headers": {"User-Agent": "Mozilla/5.0 Agentic-RAG-Project"}},
    )
    raw_docs = loader.load()
    print("Loaded documents:", len(raw_docs))

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = splitter.split_documents(raw_docs)
    print("Total chunks:", len(chunks))

    # 3. Create the Pinecone index if needed (384 dims for MiniLM)
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    existing = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)
    print("Pinecone index ready:", INDEX_NAME)

    # 4. Clear old vectors so re-running does not create duplicates
    try:
        pc.Index(INDEX_NAME).delete(delete_all=True, namespace=NAMESPACE)
    except Exception:
        pass  # namespace does not exist yet on the first run

    # 5. Embed and upload
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        index_name=INDEX_NAME,
        namespace=NAMESPACE,
    )
    print("Done. Chunks uploaded to Pinecone.")


if __name__ == "__main__":
    main()