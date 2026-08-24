
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TextChunk:
    document_id: str
    document_name: str

    page_number: int

    chunk_id: str
    text: str

    metadata: dict = field(default_factory=dict)


@dataclass
class ImageChunk:
    document_id: str
    document_name: str

    page_number: int

    image_id: str
    image_path: str

    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    id: str
    document_id: str
    document_name: str
    page_number: int

    content_type: str

    text: Optional[str]

    score: float

    metadata: dict = field(default_factory=dict)