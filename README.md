# Codebasics FAQ Assistant - Offline App

A fully offline Retrieval-Augmented Generation (RAG) application for answering questions about Codebasics bootcamp and courses. Built with Streamlit, FAISS, and Hugging Face transformers.

## Features

- 🎓 **Codebasics Focused**: Specialized for Codebasics bootcamp FAQs
- 🤖 **Fully Offline**: All models run locally, no API calls required
- 🔍 **Semantic Search**: Uses FAISS for fast similarity search
- 💬 **RAG Pipeline**: Combines retrieval with language model generation
- 🎨 **User-Friendly UI**: Clean Streamlit interface
- ⚙️ **Configurable**: Adjustable retrieval and generation parameters

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Installation

1. **Clone or navigate to the project directory**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize the system** (builds FAISS index):
   ```bash
   python initialize.py
   ```
   
   This will:
   - Load the FAQ data from `codebasics_faqs.csv`
   - Create embeddings using sentence-transformers
   - Build and save the FAISS index
   - Download required models (if not already cached)

4. **Run the app**:
   ```bash
   streamlit run app.py
   ```

   The app will open in your default web browser at `http://localhost:8501`

## Usage

1. Enter your question in the text input field
2. Click "Ask" or press Enter
3. View the generated answer and retrieved source documents
4. Adjust settings in the sidebar (number of documents to retrieve, max tokens)

## Project Structure

```
.
├── app.py                 # Main Streamlit application
├── initialize.py          # Script to build FAISS index
├── requirements.txt       # Python dependencies
├── codebasics_faqs.csv    # FAQ data (input)
├── faiss_index.bin        # FAISS index (generated)
└── metadata.pkl           # Document metadata (generated)
```

## Models Used

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Language Model**: `google/flan-t5-small`

Both models are downloaded automatically from Hugging Face on first use and cached locally.

## How It Works

1. **Retrieval**: User query is embedded and searched against the FAISS index
2. **Context Building**: Top-k most relevant documents are retrieved
3. **Generation**: Retrieved context is combined with the query in a prompt
4. **Answer**: The language model generates an answer based on the context

## Notes

- First run will download models (~500MB total), which may take a few minutes
- The app works best with GPU but will fall back to CPU automatically
- All data and models are stored locally - completely offline operation

## Troubleshooting

- **Index not found**: Run `python initialize.py` first
- **Encoding errors**: Ensure `codebasics_faqs.csv` uses UTF-8 or CP1252 encoding
- **Out of memory**: Reduce batch size or use CPU instead of GPU

## License

This project is for educational purposes.

