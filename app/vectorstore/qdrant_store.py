import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from app.config.settings import settings


class QdrantStore:

    def __init__(
        self,
        collection_name: str = settings.COLLECTION_NAME,
    ):

        self.collection_name = collection_name

        self.client = QdrantClient(
            path=str(settings.QDRANT_PATH)
        )

    # =====================================================
    # COLLECTION
    # =====================================================

    def create_collection(
        self,
        vector_size: int,
    ):

        collections = self.client.get_collections()

        names = [
            collection.name
            for collection in collections.collections
        ]

        if self.collection_name not in names:

            self.client.create_collection(

                collection_name=self.collection_name,

                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ), 
            )

    # =====================================================
    # UPSERT
    # =====================================================

    def upsert(
        self,
        point_id,
        vector,
        payload,
    ):

        # Qdrant local storage requires a valid UUID
        qdrant_id = str(uuid.uuid4())

        point = PointStruct(
            id=qdrant_id,
            vector=vector,
            payload=payload,
        )

        self.client.upsert(
            collection_name=self.collection_name,
            points=[point],
        )

        return qdrant_id

    # =====================================================
    # SEARCH
    # =====================================================

    def search(
        self,
        vector,
        limit: int,
    ):

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit,
            with_payload=True,
        )

        return results.points