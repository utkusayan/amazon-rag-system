"""
Cross-encoder reranking module for the RAG pipeline.

Provides post-RRF reranking using a cross-encoder model to improve
search relevance by scoring (query, document) pairs jointly.
"""
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# Lazy-loaded singleton to avoid import cost on every request
_cross_encoder = None
_cross_encoder_model_name = None


def _get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """
    Lazy-load and cache the cross-encoder model.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        A ``CrossEncoder`` instance.
    """
    global _cross_encoder, _cross_encoder_model_name
    if _cross_encoder is None or _cross_encoder_model_name != model_name:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder model: {model_name}")
        _cross_encoder = CrossEncoder(model_name)
        _cross_encoder_model_name = model_name
    return _cross_encoder


def rerank_products(
    query: str,
    products: List[Dict[str, Any]],
    top_k: int = 10,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """
    Rerank a list of products using a cross-encoder.

    The cross-encoder scores each (query, product_text) pair and
    returns the top-k products sorted by relevance score.

    Args:
        query: User search query.
        products: Candidate products (e.g. RRF top-20/30).
        top_k: Number of products to return after reranking.
        model_name: Cross-encoder model to use.

    Returns:
        Reranked list of product dicts (length ≤ top_k).
    """
    if not products:
        return []

    if len(products) <= 1:
        return products[:top_k]

    encoder = _get_cross_encoder(model_name)

    # Build (query, document) pairs
    pairs = []
    for product in products:
        doc_text = _build_product_text(product)
        pairs.append((query, doc_text))

    # Score all pairs in a single batch
    scores = encoder.predict(pairs, show_progress_bar=False)

    # Attach scores and sort descending
    scored = list(zip(products, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked = [p for p, _ in scored[:top_k]]
    logger.info(
        f"Reranked {len(products)} products -> top {len(reranked)} "
        f"(best={scores[scored[0][1] if False else 0]:.3f})"  # noqa – guarded
    )
    # Log top-3 scores for debugging
    for i, (prod, score) in enumerate(scored[:3]):
        logger.debug(f"  Rerank #{i+1}: score={score:.4f} title={prod.get('title', '')[:60]}")

    return reranked


def rerank_reviews(
    query: str,
    reviews: List[Dict[str, Any]],
    top_k: int = 5,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """
    Rerank reviews using a cross-encoder for better relevance.

    Args:
        query: User query.
        reviews: Candidate reviews from BM25 search.
        top_k: Number of reviews to return.
        model_name: Cross-encoder model to use.

    Returns:
        Reranked list of review dicts.
    """
    if not reviews or len(reviews) <= 1:
        return reviews[:top_k]

    encoder = _get_cross_encoder(model_name)

    pairs = []
    for review in reviews:
        review_text = review.get("text", "")[:500]  # cap to avoid long inputs
        pairs.append((query, review_text))

    scores = encoder.predict(pairs, show_progress_bar=False)

    scored = sorted(zip(reviews, scores), key=lambda x: x[1], reverse=True)

    reranked = [r for r, _ in scored[:top_k]]
    logger.debug(f"Reranked {len(reviews)} reviews -> top {len(reranked)}")
    return reranked


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_product_text(product: Dict[str, Any]) -> str:
    """
    Build a compact text representation of a product for cross-encoder scoring.
    """
    parts = []
    title = product.get("title", "")
    if title:
        parts.append(title)

    features = product.get("features", "")
    if features and isinstance(features, str):
        parts.append(features[:200])

    description = product.get("description", "")
    if description and isinstance(description, str):
        parts.append(description[:200])

    store = product.get("store", "")
    if store:
        parts.append(f"Brand: {store}")

    price = product.get("price")
    if price:
        parts.append(f"${price:.2f}")

    rating = product.get("average_rating")
    if rating:
        parts.append(f"{rating:.1f} stars")

    return " | ".join(parts)
