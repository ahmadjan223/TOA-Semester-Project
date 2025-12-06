import os
import torch
import pandas as pd
import numpy as np
import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page config
st.set_page_config(
    page_title="FAQ RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'embed_model' not in st.session_state:
    st.session_state.embed_model = None
if 'llm' not in st.session_state:
    st.session_state.llm = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'index' not in st.session_state:
    st.session_state.index = None
if 'metadata' not in st.session_state:
    st.session_state.metadata = None
if 'device' not in st.session_state:
    st.session_state.device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_models():
    """Load embedding model and LLM"""
    device = st.session_state.device
    
    # Load embedding model
    embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embed_model = SentenceTransformer(embed_model_name, device=device)
    
    # Load LLM
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    
    return embed_model, llm, tokenizer

def load_index_and_metadata():
    """Load FAISS index and metadata"""
    if not os.path.exists("faiss_index.bin") or not os.path.exists("metadata.pkl"):
        st.error("Index files not found! Please run 'python initialize.py' first.")
        return None, None
    
    index = faiss.read_index("faiss_index.bin")
    metadata = pd.read_pickle("metadata.pkl")
    
    return index, metadata

def retrieve(query: str, k: int = 3):
    """Retrieve relevant documents from FAISS index"""
    if st.session_state.index is None or st.session_state.embed_model is None:
        return []
    
    # Encode query
    query_embedding = st.session_state.embed_model.encode([query], convert_to_numpy=True)
    
    # Search FAISS index
    distances, indices = st.session_state.index.search(query_embedding, k)
    
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        row_meta = st.session_state.metadata.iloc[idx]
        results.append({
            "score": float(dist),
            "id": row_meta["id"],
            "question": row_meta["question"],
            "answer": row_meta["answer"],
        })
    return results

def build_context(retrieved_docs):
    """Build context string from retrieved documents"""
    context_parts = []
    for i, doc in enumerate(retrieved_docs, start=1):
        context_parts.append(
            f"[Doc {i}]\nQ: {doc['question']}\nA: {doc['answer']}"
        )
    return "\n\n".join(context_parts)

def rag_answer(query: str, k: int = 3, max_new_tokens: int = 128):
    """Generate answer using RAG pipeline"""
    # 1) Retrieve relevant entries
    retrieved_docs = retrieve(query, k=k)
    
    if not retrieved_docs:
        return "I could not find any relevant information in the knowledge base.", []
    
    # 2) Build context string
    context = build_context(retrieved_docs)
    
    # 3) Build prompt for the model
    prompt = (
        "You are a helpful assistant answering questions about Codebasics bootcamp and courses.\n"
        "Use ONLY the information in the CONTEXT below. If the answer is not in the context, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n"
        "ANSWER:"
    )
    
    # 4) Tokenize and generate
    inputs = st.session_state.tokenizer(prompt, return_tensors="pt", truncation=True).to(st.session_state.device)
    
    with torch.no_grad():
        outputs = st.session_state.llm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True
        )
    
    answer = st.session_state.tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer, retrieved_docs

# Main UI
st.title("🎓 Codebasics FAQ Assistant")
st.markdown("**Your intelligent assistant for Codebasics bootcamp questions**")
st.markdown("*Ask questions about enrollment, courses, technical support, and more. Works completely offline!*")

# Load models and index
if not st.session_state.models_loaded:
    with st.spinner("Loading models (this may take a minute on first run)..."):
        try:
            st.session_state.embed_model, st.session_state.llm, st.session_state.tokenizer = load_models()
            st.session_state.index, st.session_state.metadata = load_index_and_metadata()
            if st.session_state.index is not None:
                st.session_state.models_loaded = True
                st.success("Models loaded successfully!")
            else:
                st.error("Failed to load index. Please run 'python initialize.py' first.")
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            st.stop()

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    k_retrieval = st.slider("Number of documents to retrieve", 1, 10, 3)
    max_tokens = st.slider("Max tokens for answer", 50, 300, 128)
    
    st.markdown("---")
    st.markdown("### 💡 Sample Questions")
    sample_questions = [
        "I have never done programming in my life. Can I take this bootcamp?",
        "How long will it take to finish this bootcamp?",
        "What kind of skills can I expect to learn in this bootcamp?",
        "Do you provide any job assistance?",
        "Does this bootcamp have lifetime access?",
        "Can I attend this bootcamp while working full time?",
        "Is there any prerequisite for taking this bootcamp?",
        "Why should I trust Codebasics?",
    ]
    
    for i, sq in enumerate(sample_questions):
        if st.button(f"💬 {sq[:50]}...", key=f"sample_{i}", use_container_width=True):
            st.session_state.sample_query = sq
    
    st.markdown("---")
    st.markdown("### 📊 System Info")
    st.write(f"Device: {st.session_state.device}")
    if st.session_state.index is not None:
        st.write(f"Index size: {st.session_state.index.ntotal} documents")

# Main query interface
# Check if sample question was clicked
if 'sample_query' in st.session_state:
    default_query = st.session_state.sample_query
    del st.session_state.sample_query
else:
    default_query = ""

query = st.text_input("Enter your question:", value=default_query, placeholder="e.g., Can I take this bootcamp if I have no programming experience?")

if st.button("Ask", type="primary") or query:
    if query:
        with st.spinner("Searching and generating answer..."):
            answer, retrieved_docs = rag_answer(query, k=k_retrieval, max_new_tokens=max_tokens)
        
        # Display answer
        st.markdown("### 💬 Answer")
        st.info(answer)
        
        # Display retrieved documents
        if retrieved_docs:
            st.markdown("### 📚 Retrieved Documents")
            for i, doc in enumerate(retrieved_docs, start=1):
                with st.expander(f"Document {i} (Distance: {doc['score']:.4f})"):
                    st.markdown(f"**Question:** {doc['question']}")
                    st.markdown(f"**Answer:** {doc['answer']}")

# Footer
st.markdown("---")
st.markdown("**Note:** This app runs completely offline. All models are loaded locally.")
st.markdown("**Codebasics** - Empowering learners with data analytics skills")

