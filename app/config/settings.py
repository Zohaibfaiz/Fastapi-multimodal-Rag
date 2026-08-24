
from pathlib import Path
from dotenv import load_dotenv
import os


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


class Settings:
    """
    Central configuration for the complete RAG system.

    Changing models or database settings should normally
    require changes only here.
    """

    # -----------------------------
    # Paths
    # -----------------------------

    PDF_DIR = BASE_DIR / "data" / "pdfs"
    IMAGE_DIR = BASE_DIR / "data" / "images"
    QDRANT_PATH = BASE_DIR / "qdrant_data"

    # -----------------------------
    # Qdrant
    # -----------------------------

    COLLECTION_NAME = os.getenv(
        "QDRANT_COLLECTION",
        "multimodal_documents"
    )

    # -----------------------------
    # Embedding model
    # -----------------------------

    CLIP_MODEL_NAME = os.getenv(
        "CLIP_MODEL",
        "openai/clip-vit-base-patch32"
    )

    # CLIP ViT-B/32 embedding dimension
    EMBEDDING_DIM = 512

    # -----------------------------
    # Chunking
    # -----------------------------

    CHUNK_SIZE =2000
    CHUNK_OVERLAP = 500

    # -----------------------------
    # Retrieval
    # -----------------------------

    DENSE_TOP_K = 20
    KEYWORD_TOP_K = 20

    FINAL_TOP_K = 8

    RRF_K = 60

    # -----------------------------
    # Device
    # -----------------------------

    DEVICE = os.getenv("DEVICE", "cpu")


settings = Settings()