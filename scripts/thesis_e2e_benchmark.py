#!/usr/bin/env python3
"""
Thesis E2E Benchmark Script - Comprehensive Real-World Testing

Tests the full RAG pipeline with:
1. Query Classification (Rule-based vs LLM vs Hybrid)
2. Search Relevance (MRR, NDCG@10, Precision@5)
3. Robustness (Typos, Slang handling)
4. Multi-turn Conversation handling
5. LLM Response Quality Scoring
6. Latency Distribution

Uses real Weaviate data and actual brands from the dataset.

Run with: python scripts/thesis_e2e_benchmark.py
"""
import sys
import os
import json
import time
import csv
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            if '=' in line and not line.startswith('#'):
                key, value = line.strip().split('=', 1)
                os.environ[key] = value


# =============================================================================
# METRICS CALCULATION
# =============================================================================

def calculate_mrr(rankings: List[int]) -> float:
    """Calculate Mean Reciprocal Rank."""
    if not rankings:
        return 0.0
    reciprocal_ranks = [1.0 / r if r > 0 else 0.0 for r in rankings]
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def calculate_ndcg(relevance_scores: List[List[int]], k: int = 10) -> float:
    """Calculate Normalized Discounted Cumulative Gain."""
    def dcg(scores, k):
        return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(scores[:k]))
    
    ndcg_scores = []
    for scores in relevance_scores:
        if not scores:
            ndcg_scores.append(0.0)
            continue
        ideal = sorted(scores, reverse=True)
        ideal_dcg = dcg(ideal, k)
        if ideal_dcg == 0:
            ndcg_scores.append(0.0)
        else:
            ndcg_scores.append(dcg(scores, k) / ideal_dcg)
    
    return sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0


def calculate_precision_at_k(relevant_counts: List[Tuple[int, int]], k: int = 5) -> float:
    """Calculate Precision@K."""
    if not relevant_counts:
        return 0.0
    precisions = [rel / min(total, k) if total > 0 else 0.0 for rel, total in relevant_counts]
    return sum(precisions) / len(precisions)


def calculate_classification_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    """Calculate classification metrics."""
    if not y_true or not y_pred:
        return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0}
    
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)
    
    classes = set(y_true) | set(y_pred)
    precision_scores, recall_scores, f1_scores = [], [], []
    
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
    
    return {
        'accuracy': accuracy,
        'precision': sum(precision_scores) / len(precision_scores) if precision_scores else 0,
        'recall': sum(recall_scores) / len(recall_scores) if recall_scores else 0,
        'f1_score': sum(f1_scores) / len(f1_scores) if f1_scores else 0
    }


# =============================================================================
# BENCHMARK RUNNERS
# =============================================================================

class ThesisBenchmark:
    def __init__(self):
        self.results = {
            'classification': {'rule_based': [], 'llm_based': [], 'hybrid': []},
            'robustness': {'typos': [], 'slang': []},
            'search_relevance': [],
            'multi_turn': [],
            'llm_quality': [],
            'latencies': []
        }
        self.weaviate_client = None
        self.llm_client = None
        self.llm_router = None
        self.rag_system = None
        
    def setup(self):
        """Initialize all components."""
        print("Setting up benchmark components...")
        
        # Weaviate
        try:
            import weaviate
            self.weaviate_client = weaviate.connect_to_local(host='localhost', port=8079)
            print("  [OK] Weaviate connected")
        except Exception as e:
            print(f"  [FAIL] Weaviate failed: {e}")
        
        # LLM Client
        try:
            from src.llm.llm_client import LLMClient
            self.llm_client = LLMClient()
            print("  [OK] LLM client initialized")
        except Exception as e:
            print(f"  [FAIL] LLM client failed: {e}")
        
        # Query Router
        try:
            from src.rag.query_router_llm import LLMQueryRouter
            self.llm_router = LLMQueryRouter(llm_client=self.llm_client, use_llm=True)
            print("  [OK] LLM router initialized")
        except Exception as e:
            print(f"  [FAIL] LLM router failed: {e}")
        
        # Rule-based router
        try:
            from src.rag.query_router import detect_query_type
            self.rule_based_classify = detect_query_type
            print("  [OK] Rule-based router initialized")
        except Exception as e:
            print(f"  [FAIL] Rule-based router failed: {e}")
            self.rule_based_classify = None
        
        # RAG System
        try:
            from src.rag.rag_system import RAGSystemWithLLM
            self.rag_system = RAGSystemWithLLM(
                client=self.weaviate_client, 
                llm_client=self.llm_client,
                use_llm=True
            )
            print("  [OK] RAG system initialized")
        except Exception as e:
            print(f"  [FAIL] RAG system failed: {e}")
        
        print()
    
    def cleanup(self):
        """Clean up resources."""
        if self.weaviate_client:
            self.weaviate_client.close()
    
    def load_benchmark_data(self) -> Dict:
        """Load benchmark dataset v2."""
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'benchmark_dataset_v2.json')
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    # -------------------------------------------------------------------------
    # 1. QUERY CLASSIFICATION BENCHMARK
    # -------------------------------------------------------------------------
    def run_classification_benchmark(self, data: Dict) -> Dict:
        """Run query classification benchmark."""
        print("=" * 70)
        print("  BENCHMARK 1: QUERY CLASSIFICATION")
        print("=" * 70 + "\n")
        
        queries = data['query_classification']
        print(f"Testing {len(queries)} queries...\n")
        
        ground_truth = []
        rule_pred, llm_pred, hybrid_pred = [], [], []
        rule_times, llm_times, hybrid_times = [], [], []
        
        for i, item in enumerate(queries):
            query = item['query']
            expected = item['expected_type']
            ground_truth.append(expected)
            
            if (i + 1) % 25 == 0:
                print(f"  Progress: {i + 1}/{len(queries)}")
            
            # Rule-based
            if self.rule_based_classify:
                start = time.time()
                try:
                    pred = self.rule_based_classify(query)
                    rule_times.append((time.time() - start) * 1000)
                    rule_pred.append(pred)
                except:
                    rule_pred.append('unknown')
                    rule_times.append(0)
            
            # Hybrid FIRST (uses fast pattern matching + LLM fallback)
            # Run hybrid before LLM-only to get accurate timing (avoid LLM response caching)
            if self.llm_router:
                start = time.time()
                try:
                    result = self.llm_router.classify(query)  # Default hybrid behavior
                    elapsed = (time.time() - start) * 1000
                    hybrid_pred.append(result.get('query_type', 'unknown'))
                    hybrid_times.append(elapsed)
                    self.results['latencies'].append(elapsed)
                except Exception as e:
                    hybrid_pred.append('unknown')
                    hybrid_times.append(0)
            
            # LLM-based (force LLM, skip fast pattern matching)
            # Note: This may benefit from caching after hybrid call
            if self.llm_router:
                start = time.time()
                try:
                    result = self.llm_router.classify(query, force_llm=True)
                    elapsed = (time.time() - start) * 1000
                    llm_pred.append(result.get('query_type', 'unknown'))
                    llm_times.append(elapsed)
                except Exception as e:
                    llm_pred.append('unknown')
                    llm_times.append(0)
        
        # Calculate metrics
        results = {}
        
        if rule_pred:
            metrics = calculate_classification_metrics(ground_truth, rule_pred)
            results['rule_based'] = {
                **metrics,
                'avg_time_ms': sum(rule_times) / len(rule_times) if rule_times else 0,
                'correct': sum(1 for t, p in zip(ground_truth, rule_pred) if t == p),
                'total': len(ground_truth)
            }
        
        if llm_pred:
            metrics = calculate_classification_metrics(ground_truth, llm_pred)
            results['llm_based'] = {
                **metrics,
                'avg_time_ms': sum(llm_times) / len(llm_times) if llm_times else 0,
                'correct': sum(1 for t, p in zip(ground_truth, llm_pred) if t == p),
                'total': len(ground_truth)
            }
        
        if hybrid_pred:
            metrics = calculate_classification_metrics(ground_truth, hybrid_pred)
            results['hybrid'] = {
                **metrics,
                'avg_time_ms': sum(hybrid_times) / len(hybrid_times) if hybrid_times else 0,
                'correct': sum(1 for t, p in zip(ground_truth, hybrid_pred) if t == p),
                'total': len(ground_truth)
            }
        
        # Print results
        print("\nClassification Results:")
        print("-" * 70)
        headers = ["Method", "Accuracy", "F1-Score", "Avg Time (ms)", "Correct"]
        print(f"{'Method':<15} {'Accuracy':<12} {'F1-Score':<12} {'Avg Time':<15} {'Correct'}")
        print("-" * 70)
        for method in ['rule_based', 'llm_based', 'hybrid']:
            if method in results:
                r = results[method]
                print(f"{method:<15} {r['accuracy']*100:.1f}%{'':<6} {r['f1_score']:.3f}{'':<7} {r['avg_time_ms']:.1f}ms{'':<8} {r['correct']}/{r['total']}")
        
        return results
    
    # -------------------------------------------------------------------------
    # 2. ROBUSTNESS BENCHMARK
    # -------------------------------------------------------------------------
    def run_robustness_benchmark(self, data: Dict) -> Dict:
        """Test handling of typos and slang."""
        print("\n" + "=" * 70)
        print("  BENCHMARK 2: ROBUSTNESS (Typos & Slang)")
        print("=" * 70 + "\n")
        
        results = {'typos': {'handled': 0, 'total': 0, 'times': []}, 
                   'slang': {'handled': 0, 'total': 0, 'times': []}}
        
        # Typos
        typo_queries = data.get('robustness_typos', [])
        print(f"Testing {len(typo_queries)} typo queries...")
        
        for item in typo_queries:
            query = item['query']
            expected_type = item.get('expected_type', 'product')
            results['typos']['total'] += 1
            
            if self.llm_router:
                start = time.time()
                try:
                    result = self.llm_router.classify(query)
                    elapsed = (time.time() - start) * 1000
                    results['typos']['times'].append(elapsed)
                    self.results['latencies'].append(elapsed)
                    
                    # Check if it correctly identified as product search despite typo
                    if result.get('query_type') == expected_type:
                        results['typos']['handled'] += 1
                except:
                    pass
        
        # Slang
        slang_queries = data.get('robustness_slang', [])
        print(f"Testing {len(slang_queries)} slang queries...")
        
        for item in slang_queries:
            query = item['query']
            expected_type = item.get('expected_type', 'product')
            results['slang']['total'] += 1
            
            if self.llm_router:
                start = time.time()
                try:
                    result = self.llm_router.classify(query)
                    elapsed = (time.time() - start) * 1000
                    results['slang']['times'].append(elapsed)
                    self.results['latencies'].append(elapsed)
                    
                    if result.get('query_type') == expected_type:
                        results['slang']['handled'] += 1
                except:
                    pass
        
        # Print results
        print("\nRobustness Results:")
        print("-" * 50)
        print(f"{'Type':<15} {'Handled':<15} {'Rate':<15} {'Avg Time'}")
        print("-" * 50)
        for typ in ['typos', 'slang']:
            r = results[typ]
            rate = r['handled'] / r['total'] * 100 if r['total'] > 0 else 0
            avg_time = sum(r['times']) / len(r['times']) if r['times'] else 0
            print(f"{typ.title():<15} {r['handled']}/{r['total']:<10} {rate:.1f}%{'':<9} {avg_time:.1f}ms")
        
        return results
    
    # -------------------------------------------------------------------------
    # 3. SEARCH RELEVANCE BENCHMARK
    # -------------------------------------------------------------------------
    def run_search_relevance_benchmark(self, data: Dict) -> Dict:
        """Test search result relevance with real Weaviate data."""
        print("\n" + "=" * 70)
        print("  BENCHMARK 3: SEARCH RELEVANCE")
        print("=" * 70 + "\n")
        
        if not self.weaviate_client:
            print("  [SKIP] Weaviate not available, skipping...")
            return {}
        
        from src.rag.product_search import rrf_search_products
        
        queries = data.get('search_relevance', [])
        print(f"Testing {len(queries)} search queries with real Weaviate data...\n")
        
        rankings = []  # For MRR
        relevance_scores = []  # For NDCG
        precision_data = []  # For P@K
        times = []
        
        for i, item in enumerate(queries):
            query = item['query']
            expected_brand = item.get('expected_brand')
            expected_keywords = item.get('expected_keywords', [])
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{len(queries)}")
            
            start = time.time()
            try:
                results = rrf_search_products(self.weaviate_client, query, final_limit=10)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)
                self.results['latencies'].append(elapsed)
                
                # Calculate relevance for each result
                scores = []
                first_relevant_rank = 0
                relevant_count = 0
                
                for rank, product in enumerate(results, 1):
                    title = product.get('title', '').lower()
                    store = product.get('store', '').lower()
                    
                    # Score based on brand match and keyword match
                    score = 0
                    if expected_brand and expected_brand.lower() in store:
                        score += 2
                        if first_relevant_rank == 0:
                            first_relevant_rank = rank
                        relevant_count += 1
                    
                    for kw in expected_keywords:
                        if kw.lower() in title:
                            score += 1
                            if first_relevant_rank == 0:
                                first_relevant_rank = rank
                            relevant_count += 1
                            break
                    
                    scores.append(min(score, 3))  # Cap at 3
                
                rankings.append(first_relevant_rank if first_relevant_rank > 0 else len(results) + 1)
                relevance_scores.append(scores)
                precision_data.append((relevant_count, len(results)))
                
            except Exception as e:
                print(f"    Error on query '{query[:30]}...': {e}")
                rankings.append(0)
                relevance_scores.append([0] * 10)
                precision_data.append((0, 0))
        
        # Calculate metrics
        mrr = calculate_mrr(rankings)
        ndcg = calculate_ndcg(relevance_scores, k=10)
        precision_5 = calculate_precision_at_k(precision_data, k=5)
        avg_time = sum(times) / len(times) if times else 0
        
        results = {
            'mrr': mrr,
            'ndcg_10': ndcg,
            'precision_5': precision_5,
            'avg_time_ms': avg_time,
            'total_queries': len(queries)
        }
        
        print("\nSearch Relevance Results:")
        print("-" * 50)
        print(f"  MRR (Mean Reciprocal Rank): {mrr:.3f}")
        print(f"  NDCG@10: {ndcg:.3f}")
        print(f"  Precision@5: {precision_5:.3f}")
        print(f"  Avg Latency: {avg_time:.1f}ms")
        
        return results
    
    # -------------------------------------------------------------------------
    # 4. MULTI-TURN CONVERSATION BENCHMARK
    # -------------------------------------------------------------------------
    def run_multi_turn_benchmark(self, data: Dict) -> Dict:
        """Test multi-turn conversation handling."""
        print("\n" + "=" * 70)
        print("  BENCHMARK 4: MULTI-TURN CONVERSATIONS")
        print("=" * 70 + "\n")
        
        conversations = data.get('multi_turn_conversations', [])
        print(f"Testing {len(conversations)} multi-turn scenarios...\n")
        
        results = {
            'type_correct': 0,
            'refers_correct': 0,
            'resolution_correct': 0,
            'total': len(conversations),
            'times': []
        }
        
        for conv in conversations:
            history = conv.get('turns', [])[:-1]  # All but last
            final_query = conv.get('final_query', '')
            expected_type = conv.get('expected_type')
            expected_refers = conv.get('expected_refers_to_previous', False)
            expected_resolved = conv.get('expected_resolved_contains', [])
            
            if self.llm_router:
                start = time.time()
                try:
                    result = self.llm_router.classify(final_query, conversation_history=history)
                    elapsed = (time.time() - start) * 1000
                    results['times'].append(elapsed)
                    self.results['latencies'].append(elapsed)
                    
                    # Check type
                    if result.get('query_type') == expected_type:
                        results['type_correct'] += 1
                    
                    # Check refers_to_previous
                    if result.get('refers_to_previous', False) == expected_refers:
                        results['refers_correct'] += 1
                    
                    # Check resolution
                    resolved = result.get('resolved_query', '').lower()
                    if expected_resolved:
                        if all(term.lower() in resolved for term in expected_resolved):
                            results['resolution_correct'] += 1
                    else:
                        results['resolution_correct'] += 1  # No expectation = pass
                        
                except Exception as e:
                    pass
        
        avg_time = sum(results['times']) / len(results['times']) if results['times'] else 0
        
        print("Multi-Turn Results:")
        print("-" * 50)
        print(f"  Type Accuracy: {results['type_correct']}/{results['total']} ({results['type_correct']/results['total']*100:.1f}%)")
        print(f"  Reference Detection: {results['refers_correct']}/{results['total']} ({results['refers_correct']/results['total']*100:.1f}%)")
        print(f"  Context Resolution: {results['resolution_correct']}/{results['total']} ({results['resolution_correct']/results['total']*100:.1f}%)")
        print(f"  Avg Latency: {avg_time:.1f}ms")
        
        return results
    
    # -------------------------------------------------------------------------
    # 5. LLM QUALITY SCORING BENCHMARK
    # -------------------------------------------------------------------------
    def run_llm_quality_benchmark(self, data: Dict) -> Dict:
        """Test full pipeline and score response quality with LLM."""
        print("\n" + "=" * 70)
        print("  BENCHMARK 5: LLM RESPONSE QUALITY SCORING")
        print("=" * 70 + "\n")
        
        if not self.rag_system or not self.llm_client:
            print("  [SKIP] RAG system or LLM not available, skipping...")
            return {}
        
        queries = data.get('llm_quality_scoring', [])[:10]  # Limit to 10 for cost
        print(f"Testing {len(queries)} queries with LLM quality scoring...\n")
        
        quality_scores = {
            'relevance': [],
            'helpfulness': [],
            'accuracy': [],
            'language_quality': []
        }
        times = []
        
        for i, item in enumerate(queries):
            query = item['query']
            print(f"  [{i+1}/{len(queries)}] {query[:50]}...")
            
            start = time.time()
            try:
                # Get RAG response
                response = self.rag_system.process_query(query)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)
                self.results['latencies'].append(elapsed)
                
                response_text = response.get('response', '')[:500]
                
                # Score with LLM
                scoring_prompt = f"""You are an expert evaluator. Rate this shopping assistant chatbot response.

User Query: {query}

Chatbot Response: {response_text}

Rate each dimension from 1 to 5 (1=poor, 5=excellent):
- relevance: How relevant is the response to the query?
- helpfulness: How helpful is the response for shopping decisions?
- accuracy: How accurate/factual does the response seem?
- language_quality: How natural and well-written is the response?

Respond with ONLY a JSON object like this example:
{{"relevance": 4, "helpfulness": 5, "accuracy": 4, "language_quality": 5}}"""

                score_response = self.llm_client.generate_response(scoring_prompt, max_tokens=150)
                
                # Parse scores
                try:
                    # Extract JSON from response content
                    import re
                    response_content = score_response.get('content', '') if isinstance(score_response, dict) else str(score_response)
                    json_match = re.search(r'\{[^\}]+\}', response_content)
                    if json_match:
                        scores = json.loads(json_match.group())
                        for dim in quality_scores:
                            if dim in scores:
                                val = scores[dim]
                                if isinstance(val, (int, float)):
                                    quality_scores[dim].append(int(val))
                except Exception as parse_err:
                    print(f"    Parse error: {parse_err}")
                    
            except Exception as e:
                print(f"    Error: {e}")
        
        # Calculate averages
        avg_scores = {}
        for dim, scores in quality_scores.items():
            avg_scores[dim] = sum(scores) / len(scores) if scores else 0
        
        avg_scores['overall'] = sum(avg_scores.values()) / len(avg_scores) if avg_scores else 0
        avg_scores['avg_time_ms'] = sum(times) / len(times) if times else 0
        avg_scores['total_queries'] = len(queries)
        
        print("\nLLM Quality Scoring Results:")
        print("-" * 50)
        for dim in ['relevance', 'helpfulness', 'accuracy', 'language_quality']:
            print(f"  {dim.replace('_', ' ').title()}: {avg_scores.get(dim, 0):.2f}/5.0")
        print(f"  Overall: {avg_scores['overall']:.2f}/5.0")
        print(f"  Avg Latency: {avg_scores['avg_time_ms']:.1f}ms")
        
        return avg_scores
    
    # -------------------------------------------------------------------------
    # MAIN RUNNER
    # -------------------------------------------------------------------------
    def run_all(self):
        """Run all benchmarks."""
        print("\n" + "=" * 70)
        print("       THESIS E2E BENCHMARK - COMPREHENSIVE REAL-WORLD TESTING")
        print("=" * 70)
        print(f"\n  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("  Testing with real Weaviate data and LLM quality scoring\n")
        
        self.setup()
        data = self.load_benchmark_data()
        
        print(f"  Loaded benchmark v2: {data['metadata']['total_queries']} queries")
        print(f"  Real brands: {', '.join(data['metadata']['real_brands'][:5])}...")
        print()
        
        all_results = {}
        
        # Run all benchmarks
        all_results['classification'] = self.run_classification_benchmark(data)
        all_results['robustness'] = self.run_robustness_benchmark(data)
        all_results['search_relevance'] = self.run_search_relevance_benchmark(data)
        all_results['multi_turn'] = self.run_multi_turn_benchmark(data)
        all_results['llm_quality'] = self.run_llm_quality_benchmark(data)
        
        # Calculate latency percentiles
        latencies = sorted(self.results['latencies'])
        if latencies:
            all_results['latency'] = {
                'p50': latencies[len(latencies) // 2],
                'p95': latencies[int(len(latencies) * 0.95)],
                'p99': latencies[int(len(latencies) * 0.99)] if len(latencies) > 100 else latencies[-1],
                'total_calls': len(latencies)
            }
        
        # Save results
        self.save_results(all_results)
        
        # Print summary
        self.print_summary(all_results)
        
        self.cleanup()
        
        return all_results
    
    def save_results(self, results: Dict):
        """Save results to CSV files."""
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        
        # Classification CSV
        if 'classification' in results:
            with open(os.path.join(data_dir, 'benchmark_v2_classification.csv'), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Method', 'Accuracy', 'F1-Score', 'Avg Time (ms)', 'Correct', 'Total'])
                for method in ['rule_based', 'llm_based', 'hybrid']:
                    if method in results['classification']:
                        r = results['classification'][method]
                        writer.writerow([method, f"{r['accuracy']*100:.1f}%", f"{r['f1_score']:.3f}", 
                                        f"{r['avg_time_ms']:.1f}", r['correct'], r['total']])
        
        # Robustness CSV
        if 'robustness' in results:
            with open(os.path.join(data_dir, 'benchmark_v2_robustness.csv'), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Type', 'Handled', 'Total', 'Rate', 'Avg Time (ms)'])
                for typ in ['typos', 'slang']:
                    if typ in results['robustness']:
                        r = results['robustness'][typ]
                        rate = r['handled'] / r['total'] * 100 if r['total'] > 0 else 0
                        avg_time = sum(r['times']) / len(r['times']) if r['times'] else 0
                        writer.writerow([typ, r['handled'], r['total'], f"{rate:.1f}%", f"{avg_time:.1f}"])
        
        # Search Relevance CSV
        if 'search_relevance' in results:
            with open(os.path.join(data_dir, 'benchmark_v2_search_relevance.csv'), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Metric', 'Value'])
                r = results['search_relevance']
                writer.writerow(['MRR', f"{r.get('mrr', 0):.3f}"])
                writer.writerow(['NDCG@10', f"{r.get('ndcg_10', 0):.3f}"])
                writer.writerow(['Precision@5', f"{r.get('precision_5', 0):.3f}"])
                writer.writerow(['Avg Latency (ms)', f"{r.get('avg_time_ms', 0):.1f}"])
        
        # LLM Quality CSV
        if 'llm_quality' in results and results['llm_quality']:
            with open(os.path.join(data_dir, 'benchmark_v2_quality.csv'), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Dimension', 'Score (1-5)'])
                for dim in ['relevance', 'helpfulness', 'accuracy', 'language_quality', 'overall']:
                    writer.writerow([dim.replace('_', ' ').title(), f"{results['llm_quality'].get(dim, 0):.2f}"])
        
        # Summary text
        with open(os.path.join(data_dir, 'benchmark_v2_summary.txt'), 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("    THESIS BENCHMARK V2 - COMPREHENSIVE RESULTS\n")
            f.write(f"    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 70 + "\n\n")
            f.write(json.dumps(results, indent=2, default=str))
        
        print(f"\n  [OK] Results saved to {data_dir}/benchmark_v2_*.csv")
    
    def print_summary(self, results: Dict):
        """Print final summary."""
        print("\n" + "=" * 70)
        print("                    BENCHMARK SUMMARY")
        print("=" * 70)
        
        # Classification
        if 'classification' in results and 'llm_based' in results['classification']:
            r = results['classification']['llm_based']
            print(f"\n  Query Classification (LLM): {r['accuracy']*100:.1f}% accuracy")
        
        # Robustness
        if 'robustness' in results:
            typo_rate = results['robustness']['typos']['handled'] / results['robustness']['typos']['total'] * 100 if results['robustness']['typos']['total'] > 0 else 0
            print(f"  Robustness (Typos): {typo_rate:.1f}% handled correctly")
        
        # Search
        if 'search_relevance' in results:
            print(f"  Search Relevance (MRR): {results['search_relevance'].get('mrr', 0):.3f}")
        
        # Quality
        if 'llm_quality' in results and results['llm_quality']:
            print(f"  Response Quality: {results['llm_quality'].get('overall', 0):.2f}/5.0")
        
        # Latency
        if 'latency' in results:
            print(f"  Latency p50/p95: {results['latency']['p50']:.0f}ms / {results['latency']['p95']:.0f}ms")
        
        print("\n" + "=" * 70)
        print("                    BENCHMARK COMPLETE")
        print("=" * 70 + "\n")


def main():
    benchmark = ThesisBenchmark()
    benchmark.run_all()


if __name__ == "__main__":
    main()
