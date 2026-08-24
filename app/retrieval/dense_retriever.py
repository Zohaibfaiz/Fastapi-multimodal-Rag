
class DenseRetriever:

    def __init__(
        self,
        vector_store,
        embedding_provider,
    ):

        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def search(
        self,
        query: str,
        top_k: int,
    ):

        vector = self.embedding_provider.embed_text(
            query
        )

        return self.vector_store.search(
            vector=vector,
            limit=top_k,
        )