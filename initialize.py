"""
Initialization script to build FAISS index and save models.
Run this once before using the app.
"""
import os
import torch
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("🚀 Initializing RAG Pipeline...")
print("=" * 60)

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load CSV data
print("\n📂 Loading FAQ data...")
if not os.path.exists("codebasics_faqs.csv"):
    raise FileNotFoundError("codebasics_faqs.csv not found!")

df = pd.read_csv("codebasics_faqs.csv", encoding="cp1252")
df = df.rename(columns={"prompt": "question", "response": "answer"})
print(f"Loaded {len(df)} FAQ entries")

# Build corpus
print("\n📝 Building corpus...")
def build_corpus(df: pd.DataFrame):
    corpus_texts = []
    metadata = []

    for idx, row in df.iterrows():
        q = str(row["question"])
        a = str(row["answer"])
        doc_text = f"Question: {q}\nAnswer: {a}"
        corpus_texts.append(doc_text)
        metadata.append({"id": idx, "question": q, "answer": a})

    return corpus_texts, pd.DataFrame(metadata)

corpus_texts, metadata_df = build_corpus(df)
print(f"Built corpus with {len(corpus_texts)} documents")

# Load embedding model
print("\n🔤 Loading embedding model...")
embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embed_model = SentenceTransformer(embed_model_name, device=device)
print("Embedding model loaded")

# Compute embeddings
print("\n🧮 Computing embeddings (this may take a while)...")
corpus_embeddings = embed_model.encode(
    corpus_texts,
    convert_to_numpy=True,
    show_progress_bar=True
)
print(f"Embeddings shape: {corpus_embeddings.shape}")

# Create FAISS index
print("\n🔍 Creating FAISS index...")
dim = corpus_embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(corpus_embeddings)
print(f"Index created with {index.ntotal} vectors")

# Save index and metadata
print("\n💾 Saving index and metadata...")
faiss.write_index(index, "faiss_index.bin")
metadata_df.to_pickle("metadata.pkl")
print("✓ Index saved to faiss_index.bin")
print("✓ Metadata saved to metadata.pkl")

# Test the models (they will be downloaded automatically when app runs)
print("\n🤖 Testing LLM model (downloading if needed)...")
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
print("LLM model ready (will be loaded by app)")

print("\n" + "=" * 60)
print("✅ Initialization complete!")
print("\nYou can now run the app with: streamlit run app.py")

