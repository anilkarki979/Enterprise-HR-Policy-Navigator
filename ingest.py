import os
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings

load_dotenv()

KB_DIR = "data/hr_policy_manuals"
DB_DIR = "chroma_db"

# Bedrock embeddings model (Titan v2)
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")

AWS_REGION = os.getenv("AWS_REGION") or "us-east-1"

def build_vector_store() -> int:
    if not os.path.isdir(KB_DIR):
        raise FileNotFoundError(f"Knowledge base folder not found: {KB_DIR}")

    loader = DirectoryLoader(
        KB_DIR,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()
    if not docs:
        raise RuntimeError(f"No .md files found in {KB_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = BedrockEmbeddings(
        model_id=EMBED_MODEL_ID,
        region_name=AWS_REGION,
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="hr_kb",
    )
    return len(chunks)

if __name__ == "__main__":
    n = build_vector_store()
    print(f"✅ Built vector store with {n} chunks")
    print(f"✅ Persisted to: {DB_DIR}/ (collection: aws_kb)")
    print(f"✅ Region: {AWS_REGION}")
    print(f"✅ Embeddings model: {EMBED_MODEL_ID}")
