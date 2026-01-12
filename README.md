# RAG-AIR: Retrieval-Augmented Generation System

A lightweight, CPU-friendly **Retrieval-Augmented Generation (RAG)** system for building semantic search and question-answering pipelines on custom document collections.

RAG-AIR ingests documents, intelligently chunks them, generates embeddings using SentenceTransformers, indexes them with FAISS, and retrieves the most relevant passages for any query.

**Perfect for**: Learning RAG fundamentals, prototyping document Q&A systems, building searchable knowledge bases, or extending with LLM-based generation.

---

## Features

✨ **Core Capabilities**
- 📄 Load and process multiple document formats (`.txt`, `.md`, and more)
- ✂️ Smart overlapping chunking for better context preservation
- 🧠 Semantic embeddings via SentenceTransformers
- 🔍 Fast vector search with FAISS (Cosine/Inner Product similarity)
- 📊 Top-K retrieval with similarity scoring
- 🚀 CPU-only inference—no GPU required
- 🔧 Fully configurable pipeline parameters

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/RAG-AIR.git
cd RAG-AIR
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add Your Documents

Place your text files in `data/raw_docs/`:
```bash
cp your_documents.txt data/raw_docs/
```

### 3. Build the Index

```bash
python src/app.py --build
```

This will:
- Load documents from `data/raw_docs/`
- Split them into overlapping chunks
- Generate embeddings
- Create a FAISS index (cached in `cache/`)

### 4. Query

```bash
python src/app.py --query "What is machine learning?"
```

**Example output:**
```
[1] Score: 0.876 | "Machine learning is a subset of artificial intelligence..."
[2] Score: 0.834 | "ML algorithms learn patterns from data without explicit..."
[3] Score: 0.812 | "Supervised and unsupervised learning are two main paradigms..."
```

---

## Project Structure

```
RAG-AIR/
├── data/
│   ├── raw_docs/              # Your source documents (place .txt/.md files here)
│   └── docs/                  # Processed documents
├── cache/
│   ├── embeddings.npy         # Generated embeddings (cached)
│   └── meta.json              # Metadata and chunk info
├── src/
│   ├── config.py              # Pipeline configuration
│   ├── ingest.py              # Document loading
│   ├── chunk.py               # Text chunking logic
│   ├── embed.py               # Embedding generation
│   ├── index.py               # FAISS indexing
│   ├── qa.py                  # Query and retrieval
│   └── app.py                 # Main application (CLI)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## Configuration

Edit `src/config.py` to customize behavior:

```python
# Embedding model (from HuggingFace)
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk configuration
CHUNK_SIZE = 300              # Characters per chunk
CHUNK_OVERLAP = 50            # Overlap between chunks

# Retrieval
TOP_K = 5                     # Return top 5 results
SIMILARITY_METRIC = "cosine"  # "cosine" or "inner_product"

# Paths
DATA_DIR = "data/"
CACHE_DIR = "cache/"
```

### Key Parameters Explained

- **`CHUNK_SIZE`**: Larger values (500+) preserve more context; smaller values (100) are more granular
- **`CHUNK_OVERLAP`**: Prevents important information from being split across chunks
- **`EMB_MODEL_NAME`**: Swap for other SentenceTransformers models (e.g., `all-mpnet-base-v2` for better quality)
- **`TOP_K`**: Return fewer results for precision, more for recall

---

## Architecture

```
Documents → Chunking → Embeddings → FAISS Index
                                          ↓
                                    Vector Search ← Query
                                          ↓
                                    Ranked Results
```

1. **Ingestion**: Load raw text/markdown files
2. **Chunking**: Split into overlapping passages
3. **Embedding**: Convert chunks to dense vectors
4. **Indexing**: Build FAISS index for fast similarity search
5. **Retrieval**: Find top-K most similar chunks for any query

---

## Usage Examples

### Build Index from Documents
```bash
python src/app.py --build
```

### Search Single Query
```bash
python src/app.py --query "How does photosynthesis work?"
```

### Batch Query (from file)
```bash
python src/app.py --query-file queries.txt
```

### Use as Python Module
```python
from src.app import RAGPipeline
from src.config import Config

pipeline = RAGPipeline(Config())
pipeline.build()

results = pipeline.query("What is neural networking?", top_k=3)
for result in results:
    print(f"Score: {result['score']:.3f} | {result['text']}")
```

---

## Extending RAG-AIR

### Use a Different Embedding Model
Update `config.py`:
```python
EMB_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"  # Larger, better quality
# or
EMB_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"  # Faster
```

### Add LLM-Based Generation
```python
from src.qa import retrieve_documents
import anthropic  # or openai, ollama, etc.

docs = retrieve_documents("Your query", top_k=3)
context = "\n".join([d['text'] for d in docs])

client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-opus-4-5-20251101",
    messages=[{
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: Your query"
    }]
)
```

### Custom Preprocessing
Edit `src/ingest.py` to preprocess documents (remove headers, clean formatting, etc.)

---

## Performance Notes

- **Embedding Time**: First run generates embeddings for all chunks (~1-5 min depending on corpus size)
- **Query Time**: <100ms for typical queries (FAISS is very fast)
- **Memory**: ~100MB-1GB depending on corpus size (all in-memory for speed)
- **CPU-Only**: No GPU needed; works great on laptops

---

## Dependencies

Core libraries:
- **SentenceTransformers** - Semantic embeddings
- **FAISS** - Vector similarity search
- **LangChain** - Document processing utilities

See `requirements.txt` for full list (includes Jupyter, LLM integrations, etc.)

---

## Troubleshooting

**Q: Embeddings aren't being cached**
- Ensure `cache/` directory exists and is writable
- Check console output for errors during `--build`

**Q: Slow queries**
- Reduce `TOP_K` if you have many chunks
- Use a smaller embedding model in `config.py`

**Q: OOM errors with large corpus**
- Reduce `CHUNK_SIZE` to fewer embeddings
- Process documents in batches instead of all at once

---

## Limitations & Future Work

- Currently uses only retrieval (no LLM generation built-in)
- FAISS index is in-memory; not ideal for million+ documents
- No support for document updates (rebuild required)

**Potential enhancements:**
- Persistent storage (SQLite + vector DB like Chroma/Pinecone)
- Reranking layer for better relevance
- Streaming document ingestion
- Web UI for interactive search

---

## License

MIT License – feel free to use and modify for your projects.

---

## Contributing

Contributions welcome! Please:
1. Fork the repo
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes (`git commit -m "Add feature"`)
4. Push and open a PR

---

## Questions?

Open an issue or check the source code comments for implementation details.
