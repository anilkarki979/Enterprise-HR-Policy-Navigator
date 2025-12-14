import os
import streamlit as st
from ingest import build_vector_store
from rag import answer_question

st.set_page_config(page_title="Enterprise HR Policy Navigator", page_icon="🏢", layout="wide")
st.title("🏢 Enterprise HR Policy Navigator (RAG + Bedrock)")

st.markdown(
    "This assistant answers employee questions using the **internal HR Policy Manuals** (`data/hr_policy_manuals/`).\n"
    "It uses **RAG** (retrieval + grounded generation) and always provides **citations** to the source policy."
)

with st.sidebar:
    st.header("Controls")
    k = st.slider("Top-K retrieval", 2, 8, 4, 1)

    if st.button("🔧 Build / Rebuild Index"):
        with st.spinner("Building vector store (Bedrock embeddings + Chroma)..."):
            n = build_vector_store()
        st.success(f"Index built ✅ ({n} chunks)")

    st.divider()
    st.caption("Auth: uses your AWS credentials/SSO from the terminal session.")

question = st.text_input(
    "Ask a question:", 
    placeholder="e.g., What is the company's 401(k) match and when am I fully vested?"
)

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving + generating answer..."):
        result = answer_question(question.strip(), k=k)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")
    for s in result["retrieved_sources"]:
        st.markdown(f"- {s}")

    st.caption(f"Model: `{result['chat_model_id']}`")

    with st.expander("Show retrieved context chunks"):
        for i, d in enumerate(result["raw_docs"], start=1):
            st.markdown(f"### Chunk {i} — {d.metadata.get('source','unknown')}")
            st.code(d.page_content[:2500])