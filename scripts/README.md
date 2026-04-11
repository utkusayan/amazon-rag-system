# Scripts Directory

Executable scripts for the Amazon RAG Chatbot system.

## Directory Structure

```
scripts/
|-- chatbot.py                  # Main interactive chatbot
|-- thesis_e2e_benchmark.py     # End-to-end benchmark evaluation
|-- thesis_visualizations.py    # Chart generation for thesis
|-- thesis_comparison.py        # Method comparison analysis
|-- setup/                      # Data pipeline and Weaviate setup
|-- utils/                      # Verification and debugging tools
+-- README.md
```

## Quick Start

```bash
# Run the chatbot (from project root)
python scripts/chatbot.py
```

---

## setup/ - Data Pipeline

Scripts for initializing Weaviate and loading data.

| Script | Purpose |
|--------|---------|
| filter_data.py | Filter and sample products/reviews from raw data |
| setup_weaviate.py | Create Weaviate collections with schemas |
| load_products_only.py | Load products (with OpenAI vectorization) |
| load_reviews_fast.py | Fast parallel review loading (recommended) |
| load_reviews_only.py | Load reviews (BM25 only, no vectors) |
| load_reviews_robust.py | Robust loading with retry logic |
| reload_all_data.py | Reload all data from scratch |

### Setup Order

```bash
# 1. Filter raw data
python scripts/setup/filter_data.py

# 2. Start Weaviate
docker-compose up -d

# 3. Create collections
python scripts/setup/setup_weaviate.py

# 4. Load products (~50K, vectorized)
python scripts/setup/load_products_only.py

# 5. Load reviews (BM25 indexed)
python scripts/setup/load_reviews_fast.py
```

---

## utils/ - Utilities

Tools for verification and debugging.

| Script | Purpose |
|--------|---------|
| check_weaviate.py | Verify Weaviate connection and collection status |
| check_duplicates.py | Check for duplicate UUIDs in loaded data |
| verify_products.py | Verify products loaded correctly |
| verify_reviews.py | Verify reviews loaded correctly |
| view_weaviate_data.py | View sample data from collections |

---

## Thesis Scripts

Scripts for thesis evaluation and visualization.

| Script | Purpose |
|--------|---------|
| thesis_e2e_benchmark.py | Run full benchmark (252 queries) |
| thesis_visualizations.py | Generate charts for thesis |
| thesis_visualizations_v2.py | Updated visualization scripts |
| thesis_comparison.py | Compare search methods (BM25/Vector/RRF) |

### Running Benchmarks

```bash
# Run full benchmark evaluation
python scripts/thesis_e2e_benchmark.py

# Generate visualizations
python scripts/thesis_visualizations_v2.py
```

---

## Tests

Tests are located in the `tests/` directory at project root:

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/unit/ -v        # Unit tests (97 tests)
python -m pytest tests/integration/ -v # Integration tests

# Run Phase 2 upgrade tests directly
python tests/unit/test_phase2_upgrades.py
```

---

## Usage Notes

- Run all scripts from the project root directory
- Ensure `.env` file has `OPENAI_API_KEY` set before running
- Start Weaviate with `docker-compose up -d` before data operations
- Results are saved to `data/` directory
