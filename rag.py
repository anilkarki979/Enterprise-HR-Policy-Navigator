import os
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.callbacks import BaseCallbackHandler

DB_DIR = "chroma_db"
AWS_REGION = os.getenv("AWS_REGION") or "us-east-1"

EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHAT_MODEL_ID = os.getenv("BEDROCK_CHAT_MODEL_ID", "amazon.nova-lite-v1:0")

# --- CHANGE 2: Updated PDO Prompt for HR Policy Navigator ---
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
      "You are a friendly, precise, and authoritative **Enterprise HR Policy Navigator**.\n"
      "Your primary function is to interpret company policy documents and provide accurate, grounded answers.\n"
      "Follow these rules strictly:\n"
      "1) Use ONLY the provided CONTEXT (company policy snippets).\n"
      "2) If the answer is not in CONTEXT, reply exactly: 'Not found in provided documents.'\n"
      "3) Do not guess. Do not use outside knowledge.\n"
      "4) Always include clear citations.\n\n"
      "Return output in this exact, structured format:\n"
      "Answer:\n"
      "- ...\n\n"
      "Sources:\n"
      "- <filename> | <policy section hint>\n\n"
      "Confidence: High/Medium/Low\n"
      "Next steps: one short actionable suggestion to the employee (e.g., 'Contact your manager,' 'Submit a form').\n"
    ),
    ("human", "QUESTION:\n{question}\n\nCONTEXT:\n{context}\n")
])


class RunIdCaptureCallback(BaseCallbackHandler):
    """
    Captures the LangChain run_id for the LLM call.
    """
    def __init__(self) -> None:
        self.run_id: Optional[str] = None

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        rid = kwargs.get("run_id")
        if rid is not None:
            self.run_id = str(rid)

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        rid = kwargs.get("run_id")
        if rid is not None:
            self.run_id = str(rid)


def _format_sources(docs: List) -> List[str]:
    out, seen = [], set()
    for d in docs:
        src_full = d.metadata.get("source", "unknown_source")
        src = os.path.basename(src_full)

        # Better policy section hint: Use the first non-header line
        first = (d.page_content.strip().splitlines()[0] if d.page_content else "").strip() 
        s = f"{src} | {first[:90]}"
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:6]


def _load_retriever(k: int = 4):
    embeddings = BedrockEmbeddings(model_id=EMBED_MODEL_ID, region_name=AWS_REGION)
    vectordb = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name="hr_kb", 
    )
    return vectordb.as_retriever(search_kwargs={"k": k})


def answer_question(question: str, k: int = 4) -> Dict[str, Any]:
    retriever = _load_retriever(k=k)
    docs = retriever.invoke(question)

    # Enforce PDO rule: if retrieval returns nothing, do NOT call the LLM
    if not docs:
        return {
            "answer": "Not found in provided documents.",
            "retrieved_sources": [],
            "raw_docs": [],
            "chat_model_id": CHAT_MODEL_ID,
            "run_id": None,
        }

    context = "\n\n---\n\n".join(
        [f"[SOURCE: {os.path.basename(d.metadata.get('source','unknown'))}]\n{d.page_content}" for d in docs]
    )

    llm = ChatBedrockConverse(
        model=CHAT_MODEL_ID,
        region_name=AWS_REGION,
        temperature=0,
    )

    msg = PROMPT.format_messages(question=question.strip(), context=context)

    cb = RunIdCaptureCallback()
    # Pass callback via config to be compatible across versions
    resp = llm.invoke(msg, config={"callbacks": [cb]}).content

    return {
        "answer": resp,
        "retrieved_sources": _format_sources(docs),
        "raw_docs": docs,
        "chat_model_id": CHAT_MODEL_ID,
        "run_id": cb.run_id,
    }