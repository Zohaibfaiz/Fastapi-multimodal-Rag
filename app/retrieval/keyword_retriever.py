from rank_bm25 import BM25Okapi


class KeywordRetriever:

    def __init__(self):

        self.documents = []
        self.metadata = []

        self.bm25 = None

    def add_documents(
        self,
        documents: list,
    ):

        self.documents.extend(documents)

        self.metadata.extend(
            [
                {
                    "document_id": doc.document_id,
                    "document_name": doc.document_name,
                    "page_number": doc.page_number,
                    "chunk_id": doc.chunk_id,
                }
                for doc in documents
            ]
        )

        tokenized_documents = [
            doc.text.lower().split()
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_documents
        )

    def search(
        self,
        query: str,
        top_k: int,
    ):

        if self.bm25 is None:
            return []

        tokens = query.lower().split()

        scores = self.bm25.get_scores(tokens)

        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indexes[:top_k]:

            doc = self.documents[index]

            results.append(
                {
                    "chunk_id": doc.chunk_id,
                    "document_id": doc.document_id,
                    "document_name": doc.document_name,
                    "page_number": doc.page_number,
                    "text": doc.text,
                    "score": float(scores[index]),
                }
            )

        return results
