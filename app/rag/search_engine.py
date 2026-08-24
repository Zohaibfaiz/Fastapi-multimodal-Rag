from app.config.settings import settings


class RAGSearchEngine:

    def __init__(
        self,
        pdf_processor,
        chunker,
        image_processor,
        embedding_provider,
        vector_store,
        dense_retriever,
        keyword_retriever,
        fusion,
        reranker,
    ):

        self.pdf_processor = pdf_processor
        self.chunker = chunker
        self.image_processor = image_processor

        self.embedding_provider = embedding_provider

        self.vector_store = vector_store

        self.dense_retriever = dense_retriever
        self.keyword_retriever = keyword_retriever

        self.fusion = fusion
        self.reranker = reranker

    # =====================================================
    # INDEX PDF
    # =====================================================

    def index_pdf(
        self,
        pdf_path: str,
        document_id: str,
        document_name: str,
    ):

        pages = self.pdf_processor.extract_pages(
            pdf_path
        )

        all_chunks = []

        # ---------------------------------------------
        # Text
        # ---------------------------------------------

        for page in pages:

            chunks = self.chunker.chunk_page(
                document_id=document_id,
                document_name=document_name,
                page_number=page["page_number"],
                text=page["text"],
            )

            all_chunks.extend(chunks)

        # ---------------------------------------------
        # Store text
        # ---------------------------------------------

        for chunk in all_chunks:

            vector = self.embedding_provider.embed_text(
                chunk.text
            )

            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "content_type": "text",
                "text": chunk.text,
            }

            self.vector_store.upsert(
                point_id=chunk.chunk_id,
                vector=vector,
                payload=payload,
            )

        # ---------------------------------------------
        # Add keyword index
        # ---------------------------------------------

        self.keyword_retriever.add_documents(
            all_chunks
        )

        # ---------------------------------------------
        # Images
        # ---------------------------------------------

        images = self.image_processor.extract_images(
            pdf_path,
            document_id
        )

        for image in images:

            vector = (
                self.embedding_provider
                .embed_image(
                    image["image_path"]
                )
            )

            payload = {
                "chunk_id": image["image_id"],
                "document_id": document_id,
                "document_name": document_name,
                "page_number": image["page_number"],
                "content_type": "image",
                "image_path": image["image_path"],
            }

            self.vector_store.upsert(
                point_id=image["image_id"],
                vector=vector,
                payload=payload,
            )

        return {
            "document_id": document_id,
            "pages": len(pages),
            "text_chunks": len(all_chunks),
            "images": len(images),
        }

    # =====================================================
    # THE ONE SEARCH FUNCTION
    # =====================================================

    def search(
        self,
        query: str,
        top_k: int = settings.FINAL_TOP_K,
    ):

        # ---------------------------------------------
        # 1. Dense retrieval
        # ---------------------------------------------

        dense_results = (
            self.dense_retriever.search(
                query=query,
                top_k=settings.DENSE_TOP_K,
            )
        )

        # ---------------------------------------------
        # 2. Keyword retrieval
        # ---------------------------------------------

        keyword_results = (
            self.keyword_retriever.search(
                query=query,
                top_k=settings.KEYWORD_TOP_K,
            )
        )

        # ---------------------------------------------
        # 3. Hybrid fusion
        # ---------------------------------------------

        hybrid_results = self.fusion.fuse(
            dense_results=dense_results,
            keyword_results=keyword_results,
        )

        # ---------------------------------------------
        # 4. Candidate limit
        # ---------------------------------------------

        candidates = hybrid_results[
            :settings.DENSE_TOP_K
        ]

        # ---------------------------------------------
        # 5. Reranking
        # ---------------------------------------------

        reranked = self.reranker.rerank(
            query=query,
            results=candidates,
        )

        # ---------------------------------------------
        # 6. Final Top-K
        # ---------------------------------------------

        return reranked[:top_k]
