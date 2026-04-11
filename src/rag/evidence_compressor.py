"""
Evidence compression module for the RAG pipeline.

Deduplicates semantically similar review snippets, merges repetitive
evidence, and surfaces contradictions — reducing context token usage
while preserving diverse, high-quality signals for the LLM.
"""
import logging
import re
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)


class EvidenceCompressor:
    """
    Compress and deduplicate review evidence before passing to LLM.

    Strategies (applied in order):
        1. **Token-based Jaccard dedup** – drop reviews whose token sets
           overlap above ``similarity_threshold``.
        2. **Contradiction detection** – flag pairs of reviews with opposing
           sentiment on the same aspect.
        3. **Context budget truncation** – keep only the top-K reviews that
           fit within ``max_tokens``.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.55,
        max_tokens: int = 400,
        max_review_chars: int = 250,
    ):
        """
        Args:
            similarity_threshold: Jaccard token overlap above which two
                reviews are considered duplicates (0-1).
            max_tokens: Approximate token budget for the compressed context.
            max_review_chars: Max characters per individual review snippet.
        """
        self.similarity_threshold = similarity_threshold
        self.max_tokens = max_tokens
        self.max_review_chars = max_review_chars

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress(
        self,
        reviews: List[Dict[str, Any]],
        query: str = "",
    ) -> Dict[str, Any]:
        """
        Run the full compression pipeline.

        Args:
            reviews: Raw review list (may contain duplicates / near-dupes).
            query: User query for context (unused in v1 but reserved).

        Returns:
            Dict with keys:
                ``reviews`` – deduplicated review list
                ``contradictions`` – list of contradiction pairs
                ``stats`` – compression statistics
        """
        original_count = len(reviews)
        original_tokens = self._estimate_tokens(reviews)

        # Step 1 – deduplicate
        deduped = self.deduplicate_reviews(reviews)

        # Step 2 – detect contradictions among survivors
        contradictions = self.detect_contradictions(deduped)

        # Step 3 – truncate each review and enforce token budget
        trimmed = self._trim_to_budget(deduped)

        compressed_tokens = self._estimate_tokens(trimmed)

        stats = {
            "original_reviews": original_count,
            "deduplicated_reviews": len(trimmed),
            "removed_duplicates": original_count - len(trimmed),
            "contradictions_found": len(contradictions),
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "compression_ratio": round(
                1 - compressed_tokens / original_tokens, 3
            ) if original_tokens > 0 else 0.0,
        }
        logger.info(
            f"Evidence compression: {original_count} -> {len(trimmed)} reviews, "
            f"tokens {original_tokens} -> {compressed_tokens} "
            f"({stats['compression_ratio']:.0%} reduction)"
        )

        return {
            "reviews": trimmed,
            "contradictions": contradictions,
            "stats": stats,
        }

    def deduplicate_reviews(
        self,
        reviews: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Remove near-duplicate reviews using token-level Jaccard similarity.

        Keeps the first (higher-ranked) review when a duplicate pair is found.
        """
        if len(reviews) <= 1:
            return list(reviews)

        kept: List[Dict[str, Any]] = []
        kept_token_sets: List[set] = []

        for review in reviews:
            tokens = self._tokenize(review.get("text", ""))
            is_dup = False
            for existing_tokens in kept_token_sets:
                sim = self._jaccard(tokens, existing_tokens)
                if sim >= self.similarity_threshold:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(review)
                kept_token_sets.append(tokens)

        removed = len(reviews) - len(kept)
        if removed > 0:
            logger.debug(f"Dedup removed {removed} near-duplicate reviews")
        return kept

    def detect_contradictions(
        self,
        reviews: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Detect review pairs that likely contradict each other.

        Heuristic: reviews of the *same product* where one is very positive
        (≥4 stars) and the other is negative (≤2 stars), and both mention
        overlapping aspect keywords.
        """
        contradictions: List[Dict[str, Any]] = []
        if len(reviews) < 2:
            return contradictions

        for i in range(len(reviews)):
            for j in range(i + 1, len(reviews)):
                r1, r2 = reviews[i], reviews[j]
                # Same product?
                if r1.get("parent_asin") != r2.get("parent_asin"):
                    continue
                rating1 = r1.get("rating", 3)
                rating2 = r2.get("rating", 3)
                # Opposing sentiment?
                if not ((rating1 >= 4 and rating2 <= 2) or (rating1 <= 2 and rating2 >= 4)):
                    continue
                # Overlapping content?
                t1 = self._tokenize(r1.get("text", ""))
                t2 = self._tokenize(r2.get("text", ""))
                if self._jaccard(t1, t2) > 0.10:
                    contradictions.append({
                        "review_a_rating": rating1,
                        "review_b_rating": rating2,
                        "parent_asin": r1.get("parent_asin"),
                        "overlap_score": round(self._jaccard(t1, t2), 3),
                    })
        return contradictions

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _trim_to_budget(self, reviews: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Truncate review texts and enforce token budget."""
        result: List[Dict[str, Any]] = []
        running_tokens = 0

        for review in reviews:
            text = review.get("text", "")
            if len(text) > self.max_review_chars:
                text = text[:self.max_review_chars] + "..."

            est = len(text) // 4
            if running_tokens + est > self.max_tokens:
                break
            result.append({**review, "text": text})
            running_tokens += est

        return result

    @staticmethod
    def _tokenize(text: str) -> set:
        """Split text into a lowercase token set, stripping punctuation."""
        return set(re.findall(r"\b\w+\b", text.lower()))

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _estimate_tokens(reviews: List[Dict[str, Any]]) -> int:
        return sum(len(r.get("text", "")) // 4 for r in reviews)
