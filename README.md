# Multimodal RAG — Retrieval-Augmented Search System

A production-ready **Multimodal Retrieval-Augmented Generation (RAG)** system that indexes PDF documents (text + embedded images) and answers search queries using **hybrid retrieval** with CLIP embeddings, Qdrant vector store, BM25 keyword search, RRF fusion, and lightweight reranking — all served through a **FastAPI** REST interface.

---

## Architecture

![System Architecture](data/images/architecture.png)

### How It Works

```
PDF Upload  ──►  PDFProcessor (PyMuPDF)  ──►  TextChunker  ──►  CLIP embed_text()  ──►  Qdrant
                 ImageProcessor          ──────────────────────►  CLIP embed_image() ──►  Qdrant

Search Query ──► CLIP embed_text() ──► DenseRetriever (Qdrant ANN)
             └──────────────────────► KeywordRetriever (BM25Okapi)
                                            │
                                       RRF Fusion
                                            │
                                   LightweightReranker
                                            │
                                      Top-K Results  ──►  JSON Response
```

**Key design decisions:**
- CLIP projects both text and images into the **same 512-dim embedding space**, so a text query can directly retrieve relevant images and vice versa.
- **Hybrid retrieval** combines dense (semantic) and sparse (keyword) signals via Reciprocal Rank Fusion, making results more robust than either method alone.
- The **reranker** does a fast lexical overlap boost (no ML model needed) to surface the most relevant chunks without adding latency.

---

## Project Structure

```
multimodal_rag/
├── app/
│   ├── main.py                  # FastAPI app & dependency wiring
│   ├── config/
│   │   └── settings.py          # Central config (paths, model names, hyperparams)
│   ├── models/
│   │   └── schemas.py           # TextChunk · ImageChunk · SearchResult dataclasses
│   ├── ingestion/
│   │   ├── pdf_processor.py     # PyMuPDF page text extraction
│   │   ├── image_processor.py   # PyMuPDF embedded image extraction
│   │   └── chunker.py           # Sliding-window text chunker
│   ├── embeddings/
│   │   ├── base.py              # Abstract EmbeddingProvider interface
│   │   └── clip_embedding.py    # CLIP text + image embeddings (HuggingFace)
│   ├── vectorstore/
│   │   └── qdrant_store.py      # Qdrant local store (upsert + cosine search)
│   ├── retrieval/
│   │   ├── dense_retriever.py   # ANN search via CLIP + Qdrant
│   │   ├── keyword_retriever.py # BM25Okapi sparse search
│   │   ├── fusion.py            # Reciprocal Rank Fusion (RRF)
│   │   └── reranker.py          # Lexical overlap reranker
│   └── rag/
│       └── search_engine.py     # Orchestrates full index + search pipeline
├── data/
│   ├── pdfs/                    # Uploaded PDF files (auto-created)
│   └── images/                  # Extracted images + architecture diagram
├── qdrant_data/                 # Qdrant local persistence (auto-created)
├── .env                         # Environment variables
├── generate_architecture.py     # Script to regenerate the architecture diagram
└── README.md
```

---

## Quickstart

### 1. Clone & install dependencies

```bash
git clone https://github.com/your-username/multimodal-rag.git
cd multimodal-rag

pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env` and set your values (defaults work out of the box):

```env
QDRANT_COLLECTION=multimodal_documents
CLIP_MODEL=openai/clip-vit-base-patch32
DEVICE=cpu        # or cuda
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

The API will be live at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

---

## API Reference

### `GET /`
Health check.

```json
{ "message": "Multimodal RAG retrieval system is running" }
```

---

### `POST /pdf/upload`
Upload and index a PDF. Extracts text chunks and embedded images, embeds them with CLIP, and stores them in Qdrant + BM25 index.

**Request:** `multipart/form-data` with a `file` field.

```bash
curl -X POST http://localhost:8000/pdf/upload \
  -F "file=@/path/to/document.pdf"
```

**Response:**
```json
{
  "document_id": "3f8a1c2e-...",
  "pages": 30,
  "text_chunks": 87,
  "images": 12
}
```

---

### `GET /search?query=<text>`
Hybrid search across all indexed documents (text and images).

```bash
curl "http://localhost:8000/search?query=neural+network+architecture"
```

**Response:**
```json
{
  "query": "neural network architecture",
  "count": 8,
  "results": [
    {
      "chunk_id": "3f8a1c2e-..._p4_c0",
      "document_id": "3f8a1c2e-...",
      "document_name": "paper.pdf",
      "page_number": 4,
      "content_type": "text",
      "text": "...",
      "score": 0.0172,
      "rerank_score": 0.021
    },
    {
      "chunk_id": "3f8a1c2e-..._p4_img0",
      "content_type": "image",
      "image_path": "data/images/3f8a..._p4_img0.png",
      ...
    }
  ]
}
```

`content_type` is either `"text"` or `"image"`.

---

## Configuration

All tuneable parameters live in `app/config/settings.py`:

| Parameter | Default | Description |
|---|---|---|
| `CLIP_MODEL_NAME` | `openai/clip-vit-base-patch32` | HuggingFace CLIP model |
| `EMBEDDING_DIM` | `512` | CLIP ViT-B/32 output dimension |
| `CHUNK_SIZE` | `2000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `500` | Overlap between consecutive chunks |
| `DENSE_TOP_K` | `20` | Candidates from Qdrant ANN search |
| `KEYWORD_TOP_K` | `20` | Candidates from BM25 search |
| `FINAL_TOP_K` | `8` | Results returned to the client |
| `RRF_K` | `60` | RRF constant (higher = less aggressive fusion) |
| `DEVICE` | `cpu` | `cpu` or `cuda` |

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| PDF parsing | PyMuPDF (fitz) |
| Embeddings | CLIP ViT-B/32 via HuggingFace Transformers |
| Vector store | Qdrant (local persistence) |
| Sparse search | rank-bm25 (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | Lexical overlap (no external model) |
| Runtime | Python 3.11+ |

---

## Regenerate Architecture Diagram

```bash
python generate_architecture.py
# Saves to: data/images/architecture.png
```

---

## License

MIT
