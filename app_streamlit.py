# app_streamlit.py
import streamlit as st
from src.utils_io import save_uploaded_file, extract_text_from_pdf
from src.chunking import chunk_text
from src.embeddings_index import VectorIndex
from src.summarizer import summarize_text
from src.quiz_generator import generate_quiz
from src.rag import generate_answer
import os

st.set_page_config(page_title="Assistant Pédagogique", layout="wide")
st.title("Assistant pédagogique — Summaries, Quiz & RAG Chat")

uploaded = st.file_uploader("Upload a course PDF", type=["pdf"])
raw_text = ""
if uploaded:
    saved = save_uploaded_file(uploaded)
    st.success(f"Saved: {saved}")
    raw_text = extract_text_from_pdf(saved)
    st.write("Document length (chars):", len(raw_text))

    if st.button("Chunk & Index document"):
        chunks = chunk_text(raw_text)
        st.write(f"Chunks: {len(chunks)}")
        collection_name = os.path.splitext(os.path.basename(saved))[0]
        vi = VectorIndex(collection_name=collection_name)
        ids = [f"{collection_name}_chunk_{i}" for i in range(len(chunks))]
        metas = [{"source":collection_name,"chunk":i} for i in range(len(chunks))]
        vi.add_documents(chunks, metadatas=metas, ids=ids)
        st.success("Indexed ✅")
        st.session_state["collection_name"] = collection_name

st.header("Summarize")
length = st.selectbox("Length", ["short","medium","long"], index=1)
if st.button("Generate summary"):
    if not raw_text:
        st.warning("Upload a PDF first")
    else:
        with st.spinner("Summarizing..."):
            s = summarize_text(raw_text, length=length)
            st.markdown("**Summary**")
            st.write(s)

st.header("Generate quiz")
num_q = st.slider("Number of questions", 1, 15, 5)
if st.button("Generate quiz from document"):
    if not raw_text:
        st.warning("Upload PDF first")
    else:
        with st.spinner("Generating quiz..."):
            q = generate_quiz(raw_text, num_questions=num_q)
            st.markdown("**Quiz (JSON)**")
            st.code(q)

st.header("Ask a question (RAG)")
qtxt = st.text_input("Question")
if st.button("Ask"):
    if "collection_name" not in st.session_state:
        st.warning("Index a document first")
    else:
        coll = st.session_state["collection_name"]
        vi = VectorIndex(collection_name=coll)
        res = vi.query(qtxt, n_results=7)
        contexts = res.get("documents", [])
        answer = generate_answer(qtxt, contexts)
        st.markdown("**Answer**")
        st.write(answer)
        st.markdown("**Retrieved passages (excerpts)**")
        for i,c in enumerate(contexts):
            st.write(f"[SOURCE {i+1}]", (c or "")[:400].replace("\n"," "))

st.markdown("---")
st.info("Projet par Aziz Kallel et Amal Abid.")
