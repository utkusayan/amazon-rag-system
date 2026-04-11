"""Check for duplicate UUIDs in source data files."""
import json
import os
from pathlib import Path

# Get project root (two levels up from this file)
project_root = Path(__file__).parent.parent.parent
data_dir = project_root / 'data'

print("=" * 60)
print("CHECKING FOR DUPLICATE UUIDs IN SOURCE DATA")
print("=" * 60)

# Check products
print("\n1. Checking products for duplicates...")
parent_asins = set()
duplicates = 0
total = 0
with open(data_dir / 'sampled_products.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        total += 1
        product = json.loads(line)
        asin = product.get('parent_asin', '')
        if asin in parent_asins:
            duplicates += 1
        else:
            parent_asins.add(asin)

print(f"   Total products in file: {total:,}")
print(f"   Unique parent_asins: {len(parent_asins):,}")
print(f"   Duplicates (would be overwritten): {duplicates:,}")

# Check reviews
print("\n2. Checking reviews for UUID collisions...")
uuids = set()
duplicates = 0
total = 0
sample_dups = []

with open(data_dir / 'sampled_reviews.jsonl', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        total += 1
        review = json.loads(line)
        uuid_str = f"{review.get('parent_asin', '')}_{review.get('user_id', '')}_{review.get('timestamp', 0)}"
        if uuid_str in uuids:
            duplicates += 1
            if len(sample_dups) < 5:
                sample_dups.append(uuid_str)
        else:
            uuids.add(uuid_str)
        
        if (i + 1) % 1000000 == 0:
            print(f"   Processed {i + 1:,}...")

print(f"   Total reviews in file: {total:,}")
print(f"   Unique UUIDs: {len(uuids):,}")
print(f"   Duplicate UUIDs (would be overwritten): {duplicates:,}")
if sample_dups:
    print(f"   Sample duplicate keys: {sample_dups[:3]}")

print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)
print(f"\nProducts: {len(parent_asins):,} unique will be stored")
print(f"Reviews: {len(uuids):,} unique will be stored")
print(f"\nThis explains why Weaviate has fewer objects than your source files!")
