
import re


class LightweightReranker:

    def tokenize(self, text: str):

        return set(
            re.findall(
                r"\b\w+\b",
                text.lower()
            )
        )

    def score(
        self,
        query: str,
        text: str,
    ):

        query_tokens = self.tokenize(query)

        text_tokens = self.tokenize(text)

        if not query_tokens:
            return 0.0

        overlap = (
            query_tokens &
            text_tokens
        )

        return len(overlap) / len(query_tokens)

    def rerank(
        self,
        query: str,
        results: list,
    ):

        for result in results:

            lexical_score = self.score(
                query,
                result.get("text", "")
            )

            result["rerank_score"] = (
                0.7 * result["score"] +
                0.3 * lexical_score
            )

        results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return results