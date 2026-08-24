"""
Architecture diagram generator for Multimodal RAG system.
Run: python generate_architecture.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

# ── Output path ──────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join("data", "images")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "architecture.png")

# ── Color palette ─────────────────────────────────────────────────────────────
C = {
    "bg":       "#0F1117",
    "panel":    "#1A1D2E",
    "border":   "#2E3250",

    "blue":     "#4C8BF5",
    "purple":   "#7C5CFC",
    "teal":     "#00C9A7",
    "orange":   "#FF7B54",
    "yellow":   "#FFD166",
    "pink":     "#EF5DA8",
    "gray":     "#8892B0",
    "white":    "#E6EDF3",
    "green":    "#4AC97E",

    "arrow":    "#5A6490",
    "label":    "#A8B2D8",
}

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(22, 14))
fig.patch.set_facecolor(C["bg"])
ax.set_facecolor(C["bg"])
ax.set_xlim(0, 22)
ax.set_ylim(0, 14)
ax.axis("off")

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def box(ax, x, y, w, h, color, radius=0.25, alpha=0.18, border=None):
    """Filled rounded box with optional border."""
    fancy = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        linewidth=1.6,
        edgecolor=border or color,
        facecolor=color,
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(fancy)

def solid_box(ax, x, y, w, h, color, radius=0.2, lw=1.4):
    fancy = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=color,
        facecolor=C["panel"],
        zorder=3,
    )
    ax.add_patch(fancy)

def label(ax, x, y, txt, color=C["white"], size=9, bold=False, ha="center", va="center", zorder=4):
    weight = "bold" if bold else "normal"
    ax.text(x, y, txt, color=color, fontsize=size, fontweight=weight,
            ha=ha, va=va, zorder=zorder,
            fontfamily="DejaVu Sans")

def arrow(ax, x1, y1, x2, y2, color=C["arrow"], lw=1.4, style="->"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color,
                        lw=lw, connectionstyle="arc3,rad=0.0"),
        zorder=5,
    )

def section_header(ax, x, y, w, h, color, title, icon=""):
    box(ax, x, y, w, h, color, radius=0.3, alpha=0.12, border=color)
    label(ax, x + w/2, y + h - 0.22, f"{icon}  {title}",
          color=color, size=8.5, bold=True)

# ─────────────────────────────────────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────────────────────────────────────
label(ax, 11, 13.5, "Multimodal RAG — System Architecture",
      color=C["white"], size=15, bold=True)
label(ax, 11, 13.1,
      "PDF Ingestion  ·  CLIP Embeddings  ·  Hybrid Retrieval  ·  FastAPI",
      color=C["label"], size=9)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  1 — INPUT  (left)
# ─────────────────────────────────────────────────────────────────────────────
SEC_X, SEC_Y, SEC_W, SEC_H = 0.4, 4.5, 3.2, 7.8
section_header(ax, SEC_X, SEC_Y, SEC_W, SEC_H, C["blue"], "INPUT", "")

# FastAPI box
solid_box(ax, 0.75, 11.3, 2.5, 0.9, C["blue"])
label(ax, 2.0, 11.75, "FastAPI", color=C["blue"], size=9, bold=True)
label(ax, 2.0, 11.45, "POST /pdf/upload   GET /search",
      color=C["label"], size=7.5)

# PDF file
solid_box(ax, 0.75, 9.8, 2.5, 0.9, C["orange"])
label(ax, 2.0, 10.28, "PDF File", color=C["orange"], size=9, bold=True)
label(ax, 2.0, 9.98, "User uploaded document", color=C["label"], size=7.5)

# Text query
solid_box(ax, 0.75, 8.5, 2.5, 0.9, C["teal"])
label(ax, 2.0, 8.98, "Search Query", color=C["teal"], size=9, bold=True)
label(ax, 2.0, 8.68, "Natural language text", color=C["label"], size=7.5)

# arrows
arrow(ax, 2.0, 11.3, 2.0, 10.7, C["blue"])
arrow(ax, 2.0, 9.8, 2.0, 9.4, C["orange"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  2 — INGESTION  (centre-left)
# ─────────────────────────────────────────────────────────────────────────────
SEC_X2 = 4.0
section_header(ax, SEC_X2, 4.5, 4.0, 7.8, C["purple"], "INGESTION PIPELINE", "")

# PDF Processor
solid_box(ax, 4.3, 11.0, 3.4, 0.85, C["purple"])
label(ax, 6.0, 11.43, "PDFProcessor", color=C["purple"], size=9, bold=True)
label(ax, 6.0, 11.13, "PyMuPDF — extract pages & text",
      color=C["label"], size=7.5)

# Text Chunker
solid_box(ax, 4.3, 9.7, 3.4, 0.85, C["purple"])
label(ax, 6.0, 10.13, "TextChunker", color=C["purple"], size=9, bold=True)
label(ax, 6.0, 9.83, "2000 chars · 500 overlap",
      color=C["label"], size=7.5)

# Image Processor
solid_box(ax, 4.3, 8.4, 3.4, 0.85, C["pink"])
label(ax, 6.0, 8.83, "ImageProcessor", color=C["pink"], size=9, bold=True)
label(ax, 6.0, 8.53, "PyMuPDF — extract & save images",
      color=C["label"], size=7.5)

# Data models note
solid_box(ax, 4.3, 7.1, 3.4, 0.85, C["gray"])
label(ax, 6.0, 7.53, "Data Models", color=C["gray"], size=9, bold=True)
label(ax, 6.0, 7.23, "TextChunk · ImageChunk · SearchResult",
      color=C["label"], size=7.5)

# arrows
arrow(ax, 3.6, 11.45, 4.3, 11.45, C["purple"])
arrow(ax, 6.0, 11.0, 6.0, 10.55, C["purple"])
arrow(ax, 6.0, 9.7, 6.0, 9.25, C["purple"])
arrow(ax, 6.0, 8.4, 6.0, 7.95, C["pink"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  3 — EMBEDDINGS  (centre)
# ─────────────────────────────────────────────────────────────────────────────
SEC_X3 = 8.6
section_header(ax, SEC_X3, 4.5, 4.6, 7.8, C["teal"], "EMBEDDINGS  (CLIP)", "")

# CLIP model
solid_box(ax, 8.9, 11.0, 4.0, 0.85, C["teal"])
label(ax, 10.9, 11.43, "CLIPEmbeddingProvider", color=C["teal"], size=9, bold=True)
label(ax, 10.9, 11.13, "openai/clip-vit-base-patch32",
      color=C["label"], size=7.5)

# Text embedding
solid_box(ax, 8.9, 9.7, 1.8, 0.85, C["teal"])
label(ax, 9.8, 10.13, "embed_text()", color=C["teal"], size=8.5, bold=True)
label(ax, 9.8, 9.83, "512-dim vector", color=C["label"], size=7.5)

# Image embedding
solid_box(ax, 11.1, 9.7, 1.8, 0.85, C["pink"])
label(ax, 12.0, 10.13, "embed_image()", color=C["pink"], size=8.5, bold=True)
label(ax, 12.0, 9.83, "512-dim vector", color=C["label"], size=7.5)

# shared space note
solid_box(ax, 8.9, 8.5, 4.0, 0.75, C["yellow"])
label(ax, 10.9, 8.9, "  Shared CLIP Embedding Space  ",
      color=C["yellow"], size=8.5, bold=True)
label(ax, 10.9, 8.62, "Text & images comparable in same vector space",
      color=C["label"], size=7.5)

# arrows
arrow(ax, 7.7, 11.45, 8.9, 11.45, C["teal"])
arrow(ax, 10.9, 11.0, 9.8, 10.55, C["teal"])
arrow(ax, 10.9, 11.0, 12.0, 10.55, C["pink"])
arrow(ax, 9.8, 9.7, 10.0, 9.25, C["teal"])
arrow(ax, 12.0, 9.7, 11.8, 9.25, C["pink"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  4 — VECTOR STORE  (centre-right)
# ─────────────────────────────────────────────────────────────────────────────
SEC_X4 = 13.8
section_header(ax, SEC_X4, 6.8, 4.0, 5.5, C["orange"], "VECTOR STORE", "")

solid_box(ax, 14.1, 10.5, 3.4, 0.85, C["orange"])
label(ax, 15.8, 10.93, "QdrantStore", color=C["orange"], size=9, bold=True)
label(ax, 15.8, 10.63, "Local persistent store",
      color=C["label"], size=7.5)

solid_box(ax, 14.1, 9.3, 3.4, 0.75, C["orange"])
label(ax, 15.8, 9.70, "Collection: multimodal_documents",
      color=C["label"], size=8, bold=True)
label(ax, 15.8, 9.43, "Cosine similarity · 512-dim",
      color=C["label"], size=7.5)

solid_box(ax, 14.1, 8.1, 3.4, 0.75, C["yellow"])
label(ax, 15.8, 8.50, "upsert()  ·  search()",
      color=C["yellow"], size=8.5, bold=True)
label(ax, 15.8, 8.23, "Store & query CLIP vectors",
      color=C["label"], size=7.5)

arrow(ax, 13.3, 10.05, 14.1, 10.05, C["orange"])
arrow(ax, 15.8, 10.5, 15.8, 10.05, C["orange"])
arrow(ax, 15.8, 9.3, 15.8, 8.85, C["orange"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  5 — RETRIEVAL  (bottom centre)
# ─────────────────────────────────────────────────────────────────────────────
section_header(ax, 4.0, 0.4, 9.2, 5.6, C["green"], "HYBRID RETRIEVAL PIPELINE", "")

# Dense retriever
solid_box(ax, 4.3, 4.2, 2.6, 0.85, C["blue"])
label(ax, 5.6, 4.63, "DenseRetriever", color=C["blue"], size=9, bold=True)
label(ax, 5.6, 4.33, "CLIP text → vector → Qdrant",
      color=C["label"], size=7.5)

# BM25 keyword
solid_box(ax, 7.3, 4.2, 2.6, 0.85, C["purple"])
label(ax, 8.6, 4.63, "KeywordRetriever", color=C["purple"], size=9, bold=True)
label(ax, 8.6, 4.33, "BM25Okapi sparse search",
      color=C["label"], size=7.5)

# RRF Fusion
solid_box(ax, 5.5, 2.95, 3.0, 0.85, C["teal"])
label(ax, 7.0, 3.38, "RRF Fusion", color=C["teal"], size=9, bold=True)
label(ax, 7.0, 3.08, "Reciprocal Rank Fusion (k=60)",
      color=C["label"], size=7.5)

# Reranker
solid_box(ax, 5.5, 1.7, 3.0, 0.85, C["yellow"])
label(ax, 7.0, 2.13, "LightweightReranker", color=C["yellow"], size=9, bold=True)
label(ax, 7.0, 1.83, "0.7·RRF + 0.3·lexical overlap",
      color=C["label"], size=7.5)

# Final top-k
solid_box(ax, 5.5, 0.7, 3.0, 0.75, C["green"])
label(ax, 7.0, 1.09, "Top-K Results  (k=8)",
      color=C["green"], size=9, bold=True)
label(ax, 7.0, 0.83, "SearchResult objects returned via API",
      color=C["label"], size=7.5)

# arrows inside retrieval
arrow(ax, 5.6, 4.2, 6.5, 3.8, C["blue"])
arrow(ax, 8.6, 4.2, 7.5, 3.8, C["purple"])
arrow(ax, 7.0, 2.95, 7.0, 2.55, C["teal"])
arrow(ax, 7.0, 1.7, 7.0, 1.45, C["yellow"])

# query arrow into dense
arrow(ax, 3.6, 8.98, 5.6, 4.2, C["teal"], lw=1.1)
# dense → Qdrant
arrow(ax, 5.6, 5.05, 14.1, 9.0, C["blue"], lw=1.0)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION  6 — OUTPUT  (right)
# ─────────────────────────────────────────────────────────────────────────────
section_header(ax, 18.0, 1.5, 3.6, 5.2, C["green"], "OUTPUT", "")

solid_box(ax, 18.3, 5.1, 3.0, 0.85, C["green"])
label(ax, 19.8, 5.53, "JSON Response", color=C["green"], size=9, bold=True)
label(ax, 19.8, 5.23, "query · count · results[]",
      color=C["label"], size=7.5)

solid_box(ax, 18.3, 3.9, 3.0, 0.85, C["orange"])
label(ax, 19.8, 4.33, "Text Result", color=C["orange"], size=9, bold=True)
label(ax, 19.8, 4.03, "chunk_id · text · page · score",
      color=C["label"], size=7.5)

solid_box(ax, 18.3, 2.7, 3.0, 0.85, C["pink"])
label(ax, 19.8, 3.13, "Image Result", color=C["pink"], size=9, bold=True)
label(ax, 19.8, 2.83, "image_id · path · page · score",
      color=C["label"], size=7.5)

solid_box(ax, 18.3, 1.8, 3.0, 0.65, C["gray"])
label(ax, 19.8, 2.13, "content_type: text | image",
      color=C["label"], size=7.5)

# arrows output
arrow(ax, 8.5, 1.09, 18.3, 4.76, C["green"], lw=1.1)
arrow(ax, 19.8, 5.1, 19.8, 4.75, C["green"])
arrow(ax, 19.8, 3.9, 19.8, 3.55, C["orange"])

# ─────────────────────────────────────────────────────────────────────────────
# LEGEND
# ─────────────────────────────────────────────────────────────────────────────
legend_items = [
    (C["blue"],   "Dense Vector Retrieval"),
    (C["purple"], "Ingestion / BM25 Keyword"),
    (C["teal"],   "CLIP Embeddings / Fusion"),
    (C["orange"], "Storage / Text Result"),
    (C["pink"],   "Image Processing / Image Result"),
    (C["yellow"], "Reranking"),
    (C["green"],  "Final Output"),
]
lx, ly = 0.4, 3.9
label(ax, lx + 1.4, ly + 0.3, "LEGEND", color=C["gray"], size=8, bold=True)
for i, (color, txt) in enumerate(legend_items):
    y_pos = ly - i * 0.38
    ax.add_patch(plt.Rectangle((lx, y_pos - 0.11), 0.3, 0.26,
                                color=color, alpha=0.85, zorder=6))
    label(ax, lx + 0.45, y_pos + 0.02, txt,
          color=C["label"], size=7.5, ha="left")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
label(ax, 11, 0.2,
      "FastAPI · PyMuPDF · CLIP (HuggingFace) · Qdrant · BM25 · RRF · Python 3.11+",
      color=C["gray"], size=7.8)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight",
            facecolor=C["bg"])
plt.close()
print(f"Saved → {OUTPUT_PATH}")
