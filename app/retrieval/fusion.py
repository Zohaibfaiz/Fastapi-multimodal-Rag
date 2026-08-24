
from collections import defaultdict


class RRFFusion:

    def __init__(self, rrf_k: int = 60):

        self.rrf_k = rrf_k

    def fuse(
        self,
        dense_results,
        keyword_results,
    ):

        scores = defaultdict(float)
        documents = {}

        # -----------------------------
        # Dense ranking
        # -----------------------------

        for rank, point in enumerate(
            dense_results,
            start=1
        ):

            payload = point.payload

            chunk_id = payload["chunk_id"]

            scores[chunk_id] += (
                1 /
                (self.rrf_k + rank)
            )

            documents[chunk_id] = {
                "chunk_id": chunk_id,
                "document_id": payload["document_id"],
                "document_name": payload["document_name"],
                "page_number": payload["page_number"],
                "text": payload.get("text"),
                "content_type": payload.get(
                    "content_type",
                    "text"
                ),
            }

        # -----------------------------
        # Keyword ranking
        # -----------------------------

        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            scores[chunk_id] += (
                1 /
                (self.rrf_k + rank)
            )

            if chunk_id not in documents:

                documents[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document_id": result["document_id"],
                    "document_name": result["document_name"],
                    "page_number": result["page_number"],
                    "text": result["text"],
                    "content_type": "text",
                }

        # -----------------------------
        # Sort
        # -----------------------------

        final_results = []

        for chunk_id, score in scores.items():

            item = documents[chunk_id].copy()

            item["score"] = score

            final_results.append(item)

        final_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return final_results