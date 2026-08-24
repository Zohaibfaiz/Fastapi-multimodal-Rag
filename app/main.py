
from pathlib import Path
import uuid

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

from app.config.settings import settings

from app.ingestion.pdf_processor import PDFProcessor
from app.ingestion.chunker import TextChunker
from app.ingestion.image_processor import ImageProcessor

from app.embeddings.clip_embedding import (
    CLIPEmbeddingProvider
)

from app.vectorstore.qdrant_store import QdrantStore

from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.fusion import RRFFusion
from app.retrieval.reranker import LightweightReranker

from app.rag.search_engine import RAGSearchEngine


# =====================================================
# Create directories
# =====================================================

settings.PDF_DIR.mkdir(
    parents=True,
    exist_ok=True
)

settings.IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

settings.QDRANT_PATH.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# Services
# =====================================================

pdf_processor = PDFProcessor()

chunker = TextChunker()

image_processor = ImageProcessor(
    settings.IMAGE_DIR
)

embedding_provider = CLIPEmbeddingProvider()

vector_store = QdrantStore()

vector_store.create_collection(
    embedding_provider.dimension()
)

dense_retriever = DenseRetriever(
    vector_store=vector_store,
    embedding_provider=embedding_provider,
)

keyword_retriever = KeywordRetriever()

fusion = RRFFusion(
    rrf_k=settings.RRF_K
)

reranker = LightweightReranker()


# =====================================================
# RAG engine
# =====================================================

rag = RAGSearchEngine(
    pdf_processor=pdf_processor,
    chunker=chunker,
    image_processor=image_processor,
    embedding_provider=embedding_provider,
    vector_store=vector_store,
    dense_retriever=dense_retriever,
    keyword_retriever=keyword_retriever,
    fusion=fusion,
    reranker=reranker,
)


# =====================================================
# FastAPI
# =====================================================

app = FastAPI(
    title="Multimodal RAG Retrieval API",
    version="1.0.0",
)


@app.get("/")
def home():

    return {
        "message": "Multimodal RAG retrieval system is running"
    }


# =====================================================
# Upload PDF
# =====================================================

@app.post("/pdf/upload")
async def upload_pdf(
    file: UploadFile = File(...)
):

    document_id = str(uuid.uuid4())

    pdf_path = (
        settings.PDF_DIR /
        f"{document_id}_{file.filename}"
    )

    content = await file.read()

    with open(pdf_path, "wb") as f:
        f.write(content)

    result = rag.index_pdf(
        pdf_path=str(pdf_path),
        document_id=document_id,
        document_name=file.filename,
    )

    return JSONResponse(
        content=result
    )


# =====================================================
# Search
# =====================================================

@app.get("/search")
def search(query: str):

    results = rag.search(
        query=query
    )

    return {
        "query": query,
        "count": len(results),
        "results": results,
    }