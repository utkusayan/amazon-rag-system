#!/usr/bin/env python3
"""Quick test of LLM router."""
import sys
import os
import time

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env
from dotenv import load_dotenv
load_dotenv()

from src.rag.query_router_llm import LLMQueryRouter, quick_pattern_match, detect_query_type_with_confidence
from src.llm.llm_client import LLMClient

# Test the previously problematic queries first
print("=" * 60)
print("Previously Problematic Queries")
print("=" * 60)
problem_queries = ["what's up", "whats up", "thank you", "see you", "shipping options"]
for q in problem_queries:
    qtype, conf = detect_query_type_with_confidence(q)
    quick = quick_pattern_match(q)
    method = 'quick' if quick else 'llm/fallback'
    print(f'  "{q}" -> {qtype} ({conf:.2f}) [{method}]')

print()

tests = [
    ('what is up', 'greeting'),
    ('thank you so much', 'thanks'),
    ('find nike shoes', 'product'),
    ('is it comfortable', 'experience'),
    ('nike vs adidas', 'comparison'),
    ('xyz123', 'ambiguous'),
    ('what is the return policy', 'faq'),
    ('create a summer outfit', 'creative'),
]

c = LLMClient()
r = LLMQueryRouter(c)

print("=" * 60)
print('LLM-based classification:')
print("=" * 60)
passed = 0
for query, expected in tests:
    start = time.time()
    result = r.classify(query)
    elapsed = (time.time() - start) * 1000
    is_pass = result['query_type'] == expected
    if is_pass:
        passed += 1
    status = '✓' if is_pass else '✗'
    print(f'{status} "{query}" -> {result["query_type"]} ({result["confidence"]:.2f}) [{elapsed:.0f}ms]')

print('-' * 60)
print(f'Results: {passed}/{len(tests)} ({100*passed/len(tests):.1f}%)')
