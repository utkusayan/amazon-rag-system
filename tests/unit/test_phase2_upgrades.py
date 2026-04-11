"""
Unit Tests for Phase 2 Upgrade Modules.

Tests the new modules introduced in Phase 2:
- LatencyTracker (src/utils/timing.py)
- EvidenceCompressor (src/rag/evidence_compressor.py)
- Review scoring (src/rag/review_retriever.py — score_review, select_high_value_reviews)
- Structured output parsing (rag_system._extract_answer_from_structured)
- Config wiring (EVIDENCE_CONFIG, GENERATION_CONFIG, SEARCH_CONFIG rerank settings)

Run with: python tests/unit/test_phase2_upgrades.py
"""
import sys
import os
import time
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.timing import LatencyTracker, track_latency
from src.rag.evidence_compressor import EvidenceCompressor
from src.rag.review_retriever import score_review, select_high_value_reviews


# ================================================================
# Test Results Tracking
# ================================================================
class TestResults:
    def __init__(self):
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.failures = []

    def add_result(self, test_name: str, passed: bool, details: str = ""):
        self.total += 1
        if passed:
            self.passed += 1
            print(f"  ✅ {test_name}")
        else:
            self.failed += 1
            self.failures.append((test_name, details))
            print(f"  ❌ {test_name}: {details}")

    def print_summary(self) -> bool:
        print(f"\n{'='*60}")
        print(f"RESULTS: {self.passed}/{self.total} passed, {self.failed} failed")
        if self.failures:
            print("\nFailed tests:")
            for name, details in self.failures:
                print(f"  - {name}: {details}")
        print(f"{'='*60}")
        return self.failed == 0


results = TestResults()


# ================================================================
# 1. LatencyTracker Tests
# ================================================================
def test_latency_tracker_basic():
    """Track a single stage and verify timing."""
    tracker = LatencyTracker()
    with tracker.track("test_stage"):
        time.sleep(0.02)  # 20ms
    summary = tracker.summary()
    results.add_result(
        "LatencyTracker basic tracking",
        "test_stage" in summary and summary["test_stage"] >= 15,
        f"Expected test_stage >= 15ms, got {summary.get('test_stage')}"
    )


def test_latency_tracker_multiple_stages():
    """Track multiple stages in sequence."""
    tracker = LatencyTracker()
    with tracker.track("stage_a"):
        time.sleep(0.01)
    with tracker.track("stage_b"):
        time.sleep(0.01)
    summary = tracker.summary()
    has_both = "stage_a" in summary and "stage_b" in summary
    has_total = "total" in summary
    results.add_result(
        "LatencyTracker multiple stages",
        has_both and has_total,
        f"Missing keys. Got: {list(summary.keys())}"
    )


def test_latency_tracker_accumulates():
    """When the same stage is tracked twice, times accumulate."""
    tracker = LatencyTracker()
    with tracker.track("repeat"):
        time.sleep(0.01)
    with tracker.track("repeat"):
        time.sleep(0.01)
    summary = tracker.summary()
    results.add_result(
        "LatencyTracker accumulates same stage",
        summary.get("repeat", 0) >= 15,
        f"Expected accumulated >= 15ms, got {summary.get('repeat')}"
    )


def test_latency_tracker_manual_record():
    """Manual record() adds to summary."""
    tracker = LatencyTracker()
    tracker.record("manual", 42.0)
    summary = tracker.summary()
    results.add_result(
        "LatencyTracker manual record",
        summary.get("manual") == 42.0,
        f"Expected 42.0, got {summary.get('manual')}"
    )


def test_latency_tracker_total():
    """Total tracks wall-clock since creation."""
    tracker = LatencyTracker()
    time.sleep(0.02)
    summary = tracker.summary()
    results.add_result(
        "LatencyTracker total wall-clock",
        summary["total"] >= 15,
        f"Expected total >= 15ms, got {summary['total']}"
    )


def test_track_latency_decorator():
    """@track_latency decorator records into a tracker passed via kwargs."""
    @track_latency("decorated_fn")
    def slow_function(x, tracker=None):
        time.sleep(0.01)
        return x * 2

    tracker = LatencyTracker()
    result = slow_function(5, tracker=tracker)
    summary = tracker.summary()
    results.add_result(
        "@track_latency decorator",
        result == 10 and "decorated_fn" in summary,
        f"result={result}, keys={list(summary.keys())}"
    )


def test_track_latency_no_tracker():
    """@track_latency works without tracker (no-op)."""
    @track_latency("noop")
    def fast_function(x):
        return x + 1

    result = fast_function(3)
    results.add_result(
        "@track_latency no tracker (no-op)",
        result == 4,
        f"Expected 4, got {result}"
    )


# ================================================================
# 2. EvidenceCompressor Tests
# ================================================================
def make_review(text, asin="B001", rating=4.0, helpful=5):
    return {
        "parent_asin": asin,
        "text": text,
        "rating": rating,
        "helpful_vote": helpful,
        "verified_purchase": True,
        "timestamp": int(time.time() * 1000),
    }


def test_compressor_dedup_identical():
    """Identical reviews should be deduplicated to one."""
    comp = EvidenceCompressor(similarity_threshold=0.5)
    reviews = [
        make_review("These shoes are very comfortable and great for running"),
        make_review("These shoes are very comfortable and great for running"),
    ]
    deduped = comp.deduplicate_reviews(reviews)
    results.add_result(
        "Compressor dedup identical reviews",
        len(deduped) == 1,
        f"Expected 1, got {len(deduped)}"
    )


def test_compressor_dedup_near_duplicate():
    """Near-duplicate reviews (high Jaccard) should be deduplicated."""
    comp = EvidenceCompressor(similarity_threshold=0.5)
    reviews = [
        make_review("These running shoes are incredibly comfortable and lightweight"),
        make_review("These running shoes are incredibly comfortable and also lightweight"),
    ]
    deduped = comp.deduplicate_reviews(reviews)
    results.add_result(
        "Compressor dedup near-duplicates",
        len(deduped) == 1,
        f"Expected 1, got {len(deduped)}"
    )


def test_compressor_keeps_distinct():
    """Distinct reviews should be kept."""
    comp = EvidenceCompressor(similarity_threshold=0.5)
    reviews = [
        make_review("These shoes are great for running on trails"),
        make_review("The dress is beautiful and fits perfectly for formal events"),
    ]
    deduped = comp.deduplicate_reviews(reviews)
    results.add_result(
        "Compressor keeps distinct reviews",
        len(deduped) == 2,
        f"Expected 2, got {len(deduped)}"
    )


def test_compressor_contradiction_detection():
    """Contradicting reviews on same product should be detected."""
    comp = EvidenceCompressor()
    reviews = [
        make_review("The comfort of these shoes is amazing, great cushioning", asin="B001", rating=5.0),
        make_review("The comfort is terrible, no cushioning at all in these shoes", asin="B001", rating=1.0),
    ]
    contradictions = comp.detect_contradictions(reviews)
    results.add_result(
        "Compressor contradiction detection",
        len(contradictions) >= 1,
        f"Expected >=1 contradiction, got {len(contradictions)}"
    )


def test_compressor_no_contradiction_different_products():
    """Opposing ratings on different products are not contradictions."""
    comp = EvidenceCompressor()
    reviews = [
        make_review("Amazing shoes!", asin="B001", rating=5.0),
        make_review("Terrible quality!", asin="B002", rating=1.0),
    ]
    contradictions = comp.detect_contradictions(reviews)
    results.add_result(
        "Compressor no contradiction across products",
        len(contradictions) == 0,
        f"Expected 0, got {len(contradictions)}"
    )


def test_compressor_compress_full_pipeline():
    """Full compress() pipeline works end-to-end."""
    comp = EvidenceCompressor(similarity_threshold=0.5, max_tokens=200, max_review_chars=100)
    reviews = [
        make_review("Great shoes, very comfortable for running and daily use " * 3),
        make_review("Great shoes, very comfortable for running and daily use " * 3),  # dup
        make_review("The dress is beautiful and elegant, perfect for weddings"),
        make_review("Terrible shoes, fell apart after one week of use", rating=1.0),
    ]
    result = comp.compress(reviews)
    results.add_result(
        "Compressor full pipeline",
        "reviews" in result and "stats" in result and "contradictions" in result,
        f"Missing keys: {list(result.keys())}"
    )
    stats = result["stats"]
    results.add_result(
        "Compressor stats tracking",
        stats["removed_duplicates"] >= 1 and stats["original_reviews"] == 4,
        f"Stats: {stats}"
    )


def test_compressor_trim_to_budget():
    """Review text is trimmed to max_review_chars and token budget is enforced."""
    comp = EvidenceCompressor(max_tokens=10, max_review_chars=50)
    reviews = [
        make_review("A" * 200),  # long review
        make_review("B" * 200),
        make_review("C" * 200),
    ]
    result = comp.compress(reviews)
    trimmed = result["reviews"]
    # With max_tokens=10, only ~40 chars fit (10 tokens * ~4 chars)
    results.add_result(
        "Compressor respects token budget",
        len(trimmed) < len(reviews),
        f"Expected fewer than {len(reviews)}, got {len(trimmed)}"
    )
    if trimmed:
        results.add_result(
            "Compressor trims review text",
            len(trimmed[0]["text"]) <= 53,  # 50 + "..."
            f"Expected <=53 chars, got {len(trimmed[0]['text'])}"
        )


def test_compressor_empty_input():
    """Empty input returns empty output."""
    comp = EvidenceCompressor()
    result = comp.compress([])
    results.add_result(
        "Compressor empty input",
        len(result["reviews"]) == 0 and result["stats"]["original_reviews"] == 0,
        f"Unexpected result: {result}"
    )


# ================================================================
# 3. Review Scoring Tests
# ================================================================
def test_score_review_basic():
    """A well-formed review should produce a score in [0, 1]."""
    review = {
        "text": "These shoes are very comfortable for running",
        "rating": 5.0,
        "helpful_vote": 10,
        "verified_purchase": True,
        "timestamp": int(time.time()),
    }
    score = score_review(review, query="comfortable running shoes")
    results.add_result(
        "score_review basic range",
        0.0 <= score <= 1.0,
        f"Score {score} not in [0,1]"
    )


def test_score_review_helpful_boost():
    """A review with more helpful votes should score higher."""
    base = {"text": "Good shoes", "rating": 4.0, "verified_purchase": True, "timestamp": int(time.time())}
    low = {**base, "helpful_vote": 0}
    high = {**base, "helpful_vote": 20}
    s_low = score_review(low, query="shoes")
    s_high = score_review(high, query="shoes")
    results.add_result(
        "score_review helpful vote boost",
        s_high > s_low,
        f"Expected high > low, got {s_high} vs {s_low}"
    )


def test_score_review_query_overlap():
    """A review mentioning query terms should score higher."""
    review_match = {"text": "comfortable running shoes with great cushioning", "rating": 4.0,
                    "helpful_vote": 5, "verified_purchase": True, "timestamp": int(time.time())}
    review_nomatch = {"text": "elegant formal dress for evening parties", "rating": 4.0,
                      "helpful_vote": 5, "verified_purchase": True, "timestamp": int(time.time())}
    s_match = score_review(review_match, query="comfortable running shoes")
    s_nomatch = score_review(review_nomatch, query="comfortable running shoes")
    results.add_result(
        "score_review query overlap",
        s_match > s_nomatch,
        f"Expected match > nomatch, got {s_match} vs {s_nomatch}"
    )


def test_score_review_verified_bonus():
    """Verified purchase reviews score higher."""
    base = {"text": "Good product", "rating": 4.0, "helpful_vote": 5, "timestamp": int(time.time())}
    verified = {**base, "verified_purchase": True}
    unverified = {**base, "verified_purchase": False}
    s_v = score_review(verified, query="product")
    s_u = score_review(unverified, query="product")
    results.add_result(
        "score_review verified bonus",
        s_v > s_u,
        f"Expected verified > unverified, got {s_v} vs {s_u}"
    )


def test_score_review_empty():
    """An empty review should still return a valid score."""
    score = score_review({})
    results.add_result(
        "score_review empty review",
        0.0 <= score <= 1.0,
        f"Score {score} not in [0,1]"
    )


def test_select_high_value_reviews():
    """select_high_value_reviews returns at most max_reviews, sorted by score."""
    reviews = [
        {"text": "Very comfortable shoes for running daily", "rating": 5.0,
         "helpful_vote": 20, "verified_purchase": True, "timestamp": int(time.time())},
        {"text": "OK product", "rating": 3.0,
         "helpful_vote": 0, "verified_purchase": False, "timestamp": 0},
        {"text": "Great fit perfect for running great comfort", "rating": 4.0,
         "helpful_vote": 15, "verified_purchase": True, "timestamp": int(time.time())},
        {"text": "meh", "rating": 2.0,
         "helpful_vote": 0, "verified_purchase": False, "timestamp": 0},
    ]
    selected = select_high_value_reviews(reviews, query="comfortable running shoes", max_reviews=2)
    results.add_result(
        "select_high_value_reviews count",
        len(selected) == 2,
        f"Expected 2, got {len(selected)}"
    )
    # The best review (helpful=20, matching text) should be first
    results.add_result(
        "select_high_value_reviews ordering",
        selected[0]["helpful_vote"] > selected[1].get("helpful_vote", 0),
        f"Unexpected ordering: votes={[r.get('helpful_vote') for r in selected]}"
    )


def test_select_high_value_reviews_empty():
    """Empty input returns empty list."""
    result = select_high_value_reviews([], query="shoes")
    results.add_result(
        "select_high_value_reviews empty",
        result == [],
        f"Expected [], got {result}"
    )


# ================================================================
# 4. Structured Output Parsing Tests
# ================================================================
def test_extract_answer_from_structured_valid():
    """Valid JSON with 'answer' key extracts correctly."""
    # Import the class and instantiate with mock
    from unittest.mock import MagicMock
    from src.rag.rag_system import RAGSystemWithLLM

    client = MagicMock()
    client.collections.get.return_value = MagicMock()
    client.is_ready.return_value = True

    rag = RAGSystemWithLLM.__new__(RAGSystemWithLLM)

    raw = json.dumps({
        "answer": "Based on reviews, these shoes are very comfortable.",
        "confidence": 0.85,
        "has_sufficient_evidence": True,
        "evidence": [{"quote": "So comfortable!", "source": "review"}]
    })
    extracted = rag._extract_answer_from_structured(raw)
    results.add_result(
        "Structured output: valid JSON",
        extracted == "Based on reviews, these shoes are very comfortable.",
        f"Got: {extracted[:80]}"
    )


def test_extract_answer_from_structured_no_answer_key():
    """JSON without 'answer' key returns raw content."""
    from unittest.mock import MagicMock
    from src.rag.rag_system import RAGSystemWithLLM

    rag = RAGSystemWithLLM.__new__(RAGSystemWithLLM)

    raw = json.dumps({"confidence": 0.5})
    extracted = rag._extract_answer_from_structured(raw)
    results.add_result(
        "Structured output: no answer key",
        extracted == raw,
        f"Got: {extracted[:80]}"
    )


def test_extract_answer_from_structured_plain_text():
    """Plain text (non-JSON) falls back gracefully."""
    from unittest.mock import MagicMock
    from src.rag.rag_system import RAGSystemWithLLM

    rag = RAGSystemWithLLM.__new__(RAGSystemWithLLM)

    raw = "Here are some comfortable shoes I'd recommend..."
    extracted = rag._extract_answer_from_structured(raw)
    results.add_result(
        "Structured output: plain text fallback",
        extracted == raw,
        f"Got: {extracted[:80]}"
    )


# ================================================================
# 5. Config Wiring Tests
# ================================================================
def test_config_search_rerank_settings():
    """SEARCH_CONFIG has reranking settings."""
    from config.config import SEARCH_CONFIG
    results.add_result(
        "Config: rerank_enabled exists",
        "rerank_enabled" in SEARCH_CONFIG,
        f"Keys: {list(SEARCH_CONFIG.keys())}"
    )
    results.add_result(
        "Config: rerank_model exists",
        "rerank_model" in SEARCH_CONFIG and isinstance(SEARCH_CONFIG["rerank_model"], str),
        f"rerank_model={SEARCH_CONFIG.get('rerank_model')}"
    )
    results.add_result(
        "Config: rerank_candidates exists",
        "rerank_candidates" in SEARCH_CONFIG and SEARCH_CONFIG["rerank_candidates"] > 0,
        f"rerank_candidates={SEARCH_CONFIG.get('rerank_candidates')}"
    )


def test_config_evidence_settings():
    """EVIDENCE_CONFIG exists with expected keys."""
    from config.config import EVIDENCE_CONFIG
    expected = {"compression_enabled", "similarity_threshold", "max_context_tokens", "max_review_chars"}
    actual = set(EVIDENCE_CONFIG.keys())
    results.add_result(
        "Config: EVIDENCE_CONFIG keys",
        expected.issubset(actual),
        f"Missing: {expected - actual}"
    )


def test_config_generation_settings():
    """GENERATION_CONFIG exists with expected keys."""
    from config.config import GENERATION_CONFIG
    expected = {"structured_output_enabled", "no_answer_policy_enabled", "min_evidence_count", "low_confidence_threshold"}
    actual = set(GENERATION_CONFIG.keys())
    results.add_result(
        "Config: GENERATION_CONFIG keys",
        expected.issubset(actual),
        f"Missing: {expected - actual}"
    )


# ================================================================
# 6. Reranker Module Import & Signature Tests
# ================================================================
def test_reranker_import():
    """Reranker module imports successfully."""
    try:
        from src.rag.reranker import rerank_products, rerank_reviews, _build_product_text
        ok = True
        msg = ""
    except ImportError as e:
        ok = False
        msg = str(e)
    results.add_result("Reranker module import", ok, msg)


def test_reranker_empty_input():
    """rerank_products/rerank_reviews with empty list returns empty."""
    from src.rag.reranker import rerank_products, rerank_reviews
    products = rerank_products("shoes", [])
    reviews = rerank_reviews("shoes", [])
    results.add_result(
        "Reranker empty input",
        products == [] and reviews == [],
        f"products={products}, reviews={reviews}"
    )


def test_reranker_single_product():
    """Single product passes through without model loading."""
    from src.rag.reranker import rerank_products
    p = [{"title": "Test Shoe", "price": 50.0}]
    result = rerank_products("shoes", p, top_k=5)
    results.add_result(
        "Reranker single product passthrough",
        len(result) == 1 and result[0]["title"] == "Test Shoe",
        f"Got: {result}"
    )


def test_build_product_text():
    """_build_product_text produces a non-empty string."""
    from src.rag.reranker import _build_product_text
    product = {
        "title": "Running Shoes",
        "features": "Breathable mesh upper",
        "store": "Nike",
        "price": 89.99,
        "average_rating": 4.5,
    }
    text = _build_product_text(product)
    results.add_result(
        "build_product_text output",
        "Running Shoes" in text and "Nike" in text and "$89.99" in text,
        f"Got: {text[:100]}"
    )


# ================================================================
# Main
# ================================================================
def main():
    print("=" * 60)
    print("Phase 2 Upgrade Tests")
    print("=" * 60)

    print("\n--- LatencyTracker ---")
    test_latency_tracker_basic()
    test_latency_tracker_multiple_stages()
    test_latency_tracker_accumulates()
    test_latency_tracker_manual_record()
    test_latency_tracker_total()
    test_track_latency_decorator()
    test_track_latency_no_tracker()

    print("\n--- EvidenceCompressor ---")
    test_compressor_dedup_identical()
    test_compressor_dedup_near_duplicate()
    test_compressor_keeps_distinct()
    test_compressor_contradiction_detection()
    test_compressor_no_contradiction_different_products()
    test_compressor_compress_full_pipeline()
    test_compressor_trim_to_budget()
    test_compressor_empty_input()

    print("\n--- Review Scoring ---")
    test_score_review_basic()
    test_score_review_helpful_boost()
    test_score_review_query_overlap()
    test_score_review_verified_bonus()
    test_score_review_empty()
    test_select_high_value_reviews()
    test_select_high_value_reviews_empty()

    print("\n--- Structured Output Parsing ---")
    test_extract_answer_from_structured_valid()
    test_extract_answer_from_structured_no_answer_key()
    test_extract_answer_from_structured_plain_text()

    print("\n--- Config Wiring ---")
    test_config_search_rerank_settings()
    test_config_evidence_settings()
    test_config_generation_settings()

    print("\n--- Reranker Module ---")
    test_reranker_import()
    test_reranker_empty_input()
    test_reranker_single_product()
    test_build_product_text()

    all_passed = results.print_summary()
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
