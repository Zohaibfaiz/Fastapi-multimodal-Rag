
from typing import List

from app.models.schemas import TextChunk
from app.config.settings import settings


class TextChunker:

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        overlap: int = settings.CHUNK_OVERLAP,
    ):

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_page(
        self,
        document_id: str,
        document_name: str,
        page_number: int,
        text: str,
    ) -> List[TextChunk]:

        if not text:
            return []

        chunks = []

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + self.chunk_size

            chunk_text = text[start:end]

            chunk_id = (
                f"{document_id}_"
                f"p{page_number}_"
                f"c{chunk_number}"
            )

            chunks.append(
                TextChunk(
                    document_id=document_id,
                    document_name=document_name,
                    page_number=page_number,
                    chunk_id=chunk_id,
                    text=chunk_text.strip(),
                )
            )

            chunk_number += 1

            start = end - self.overlap

            if start < 0:
                start = 0

        return chunks