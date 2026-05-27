# IPL RAG Analytics

This repository contains an IPL analytics retrieval-augmented generation (RAG) application.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Build the vector store before using `query.py` or `rag.py`:

```bash
python ingest.py
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

5. Or run the command-line query tool:

```bash
python query.py
```

## Notes

- `ingest.py` now builds and saves a FAISS vector store in `vectorstore/`.
- `app.py`, `query.py`, and `rag.py` now handle Ollama responses more robustly.
- If you run into package issues on macOS, use `faiss-cpu` in the environment.
