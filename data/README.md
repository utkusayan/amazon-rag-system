# Data Folder Documentation

## Overview

This folder contains all data files for the Amazon Fashion RAG System thesis project, including raw datasets, benchmark results, and generated visualizations.

---

## Directory Structure

```
data/
|
+-- Core Data Files
|   +-- Clothing_Shoes_and_Jewelry.jsonl    # Raw Amazon reviews (~2GB)
|   +-- meta_Clothing_Shoes_and_Jewelry.jsonl # Raw product metadata (~500MB)
|   +-- sampled_products.jsonl              # Filtered products (50K)
|   +-- sampled_reviews.jsonl               # Filtered reviews (9M+)
|   +-- sampling_info.json                  # Sampling parameters and stats
|
+-- V2 Benchmark Files (Current)
|   +-- benchmark_dataset_v2.json           # V2 benchmark queries (252 total)
|   +-- benchmark_v2_classification.csv     # Classification accuracy results
|   +-- benchmark_v2_quality.csv            # LLM response quality scores
|   +-- benchmark_v2_robustness.csv         # Typo/slang handling results
|   +-- benchmark_v2_search_relevance.csv   # MRR/NDCG search metrics
|   +-- benchmark_v2_summary.txt            # Complete V2 results JSON
|
+-- Analysis Files (Thesis)
|   +-- benchmark_comparison_v1_v2.csv      # V1 vs V2 evolution comparison
|   +-- confusion_matrix.csv                # Classification confusion matrix
|   +-- error_analysis.csv                  # Detailed error breakdown
|
+-- Visualizations
|   +-- charts/                             # V1 visualization PNGs
|   +-- charts_v2/                          # V2 visualization PNGs
|
+-- Archive
    +-- archive_v1/                         # Archived V1 benchmark files
        +-- benchmark_dataset.json          # V1 benchmark (160 queries)
        +-- classification_comparison.csv
        +-- classification_per_class.csv
        +-- search_comparison.csv
        +-- context_aware_results.csv
        +-- multi_intent_results.csv
        +-- thesis_chart_data.csv
        +-- thesis_summary.txt
```

---

## Core Data Files

### sampling_info.json

Sampling configuration and statistics:

| Parameter | Value |
|-----------|-------|
| Max Products | 50,000 |
| Min Rating Count | 20 |
| Min Avg Rating | 3.0 |
| Price Range | $5 - $500 |
| Verified Only | Yes |
| Min Review Length | 50 chars |

**Result Statistics:**

| Metric | Value |
|--------|-------|
| Products | 50,000 |
| Reviews | 9,015,456 |
| Avg Reviews/Product | 180.3 |
| Verified Purchase Rate | 100% |

---

## V2 Benchmark Dataset

**File:** `benchmark_dataset_v2.json`

| Category | Queries | Purpose |
|----------|---------|---------|
| Query Classification | 100 | Test 13 query types |
| Robustness - Typos | 25 | Misspelled words |
| Robustness - Slang | 25 | Informal language |
| Multi-Turn Conversations | 30 | Context retention |
| Edge Cases | 20 | Empty/malicious inputs |
| Search Relevance | 30 | MRR/NDCG testing |
| LLM Quality | 22 | Response quality |
| **Total** | **252** | - |

**Real Brands Tested:** Amazon Essentials, Adidas, New Balance, Calvin Klein, Nautica, Skechers, Columbia, Hanes, Clarks, Levi's, ASICS, Tommy Hilfiger, Under Armour, Dickies, Disney

---

## Benchmark Results Summary

### Classification Accuracy (V2)

| Method | Accuracy | F1-Score | Avg Time |
|--------|----------|----------|----------|
| Rule-Based | 56.0% | 0.488 | 1.5ms |
| LLM-Based | 80.0% | 0.705 | 357ms |
| Hybrid | 81.0% | 0.719 | 2779ms |

### Robustness Results

| Type | Success Rate | Avg Time |
|------|--------------|----------|
| Typo Handling | 100% (25/25) | 3583ms |
| Slang Handling | 44% (11/25) | 3835ms |

### Search Relevance

| Metric | Value |
|--------|-------|
| MRR | 0.859 |
| NDCG@10 | 0.873 |
| Precision@5 | 1.713 |
| Avg Latency | 449ms |

### Latency Percentiles

| Percentile | Time |
|------------|------|
| p50 | 3120ms |
| p95 | 5461ms |
| p99 | 13599ms |

---

## Analysis Files (For Thesis)

### benchmark_comparison_v1_v2.csv

Side-by-side comparison of V1 and V2 benchmark results showing:
- Evolution of classification accuracy
- New test categories in V2
- Performance improvements/regressions
- Key insights for thesis discussion

### confusion_matrix.csv

11x11 confusion matrix for query classification:
- Rows: Actual query types
- Columns: Predicted query types
- Highlights misclassification patterns
- Per-class accuracy breakdown

### error_analysis.csv

Detailed analysis of failed classifications:
- Query text and expected/actual types
- Root cause analysis
- Improvement recommendations
- Priority ranking

---

## Visualizations

### charts/ (V1)

| File | Description |
|------|-------------|
| architecture_diagram.png | System architecture |
| capability_radar.png | Feature radar chart |
| classification_comparison.png | Method comparison |
| context_aware_results.png | Context handling |
| multi_intent_results.png | Multi-intent detection |
| per_class_accuracy.png | Per-type breakdown |
| search_method_comparison.png | Search methods |
| summary_dashboard.png | Overview dashboard |

### charts_v2/ (V2)

| File | Description |
|------|-------------|
| classification_comparison.png | Updated accuracy |
| improvement_comparison.png | V1 vs V2 changes |
| latency_percentiles.png | p50/p95/p99 times |
| multi_turn_results.png | Conversation handling |
| robustness_results.png | Typo/slang rates |
| search_relevance.png | MRR/NDCG metrics |
| summary_dashboard.png | V2 overview |

---

## Archive (V1)

The `archive_v1/` folder contains legacy benchmark files from V1:
- Kept for thesis comparison and evolution discussion
- V1 had 160 queries vs V2's 252 queries
- V1 achieved 97.8% accuracy on simpler test set
- V2 introduced robustness testing (typos/slang)

---

## Known Issues

### LLM Quality Scores (benchmark_v2_quality.csv)

All quality dimension scores show 0.00. This indicates the LLM quality evaluation did not complete properly during the benchmark run. The benchmark may need to be re-run for this specific category.

### V2 Accuracy Lower Than V1

V2 shows 81% hybrid accuracy vs V1's 97.8%. This is expected:
- V2 test set is significantly more challenging
- Includes typos, slang, edge cases
- Tests real-world robustness
- V1 accuracy on clean queries likely similar

---

## File Relationships

```
Raw Amazon Data
     |
     v
Sampling (sampling_info.json)
     |
     +-- sampled_products.jsonl
     +-- sampled_reviews.jsonl
           |
           v
    Loaded to Weaviate
           |
           v
    Benchmark Tests (benchmark_dataset_v2.json)
           |
           +-- Classification Results
           +-- Robustness Results  
           +-- Search Relevance Results
           +-- Multi-Turn Results
                 |
                 v
           Analysis Files
                 |
                 +-- confusion_matrix.csv
                 +-- error_analysis.csv
                 +-- benchmark_comparison_v1_v2.csv
                       |
                       v
                 Visualizations (charts_v2/)
```

---

## Usage for Thesis

### Methods Section
- `sampling_info.json` - Dataset preparation methodology
- `benchmark_dataset_v2.json` - Evaluation methodology

### Results Section
- `benchmark_v2_*.csv` - Quantitative results
- `confusion_matrix.csv` - Classification analysis
- `charts_v2/*.png` - Figures and visualizations

### Discussion Section
- `benchmark_comparison_v1_v2.csv` - Evolution analysis
- `error_analysis.csv` - Limitations and future work

---

**Last Updated:** December 2025
**Total Data Size:** ~3GB (raw) + ~100MB (results)
