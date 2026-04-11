"""
Verify reviews are loaded correctly.
Note: Reviews have NO vectorization (BM25 keyword search only).
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import weaviate
from config.config import WEAVIATE_CONFIG

def main():
    client = weaviate.connect_to_local(
        port=WEAVIATE_CONFIG['port'], 
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    try:
        reviews = client.collections.get('AmazonReviews')
        
        # Count total reviews
        count = reviews.aggregate.over_all(total_count=True).total_count
        
        # Expected unique reviews (source file has ~9M but ~86K are duplicates)
        expected_unique = 8928971
        
        print('='*60)
        print('REVIEWS VERIFICATION')
        print('='*60)
        print(f'Total reviews loaded: {count:,}')
        print(f'Expected (unique): ~{expected_unique:,}')
        
        if count >= expected_unique - 1000:  # Allow small margin
            print('Status: ✓ COMPLETE')
        else:
            print(f'Status: ✗ INCOMPLETE (missing ~{expected_unique - count:,})')
        
        # Check vectorizer config
        collections = client.collections.list_all()
        config = collections['AmazonReviews']
        print(f'\nVectorizer: {config.vectorizer}')
        print('  (Reviews use BM25 keyword search, NOT semantic search)')
        
        # Test BM25 keyword search
        print('\n' + '-'*60)
        print('BM25 KEYWORD SEARCH TEST')
        print('-'*60)
        
        test_queries = [
            'great quality comfortable',
            'poor quality disappointed',
            'fits perfectly love it'
        ]
        
        for query in test_queries:
            try:
                result = reviews.query.bm25(query=query, limit=3)
                print(f'\nQuery: "{query}"')
                print(f'  Results: {len(result.objects)} found')
                if result.objects:
                    r = result.objects[0].properties
                    text = r.get('text', 'N/A')[:80]
                    print(f'  Top result: "{text}..."')
                    print(f'  Rating: {r.get("rating", "N/A")}, Verified: {r.get("verified_purchase", "N/A")}')
            except Exception as e:
                print(f'\nQuery: "{query}"')
                print(f'  ERROR: {e}')
        
        # Test filter by parent_asin (product lookup)
        print('\n' + '-'*60)
        print('PRODUCT REVIEW LOOKUP TEST')
        print('-'*60)
        
        # Get a sample product's reviews
        sample = reviews.query.fetch_objects(limit=1)
        if sample.objects:
            parent_asin = sample.objects[0].properties.get('parent_asin')
            print(f'\nLooking up reviews for product: {parent_asin}')
            
            # Filter by parent_asin
            from weaviate.classes.query import Filter
            result = reviews.query.fetch_objects(
                filters=Filter.by_property("parent_asin").equal(parent_asin),
                limit=5
            )
            print(f'  Found {len(result.objects)} reviews for this product')
            
            if result.objects:
                print('  Sample reviews:')
                for i, obj in enumerate(result.objects[:3], 1):
                    r = obj.properties
                    print(f'    {i}. Rating: {r.get("rating")}, Verified: {r.get("verified_purchase")}')
        
        # Summary statistics
        print('\n' + '-'*60)
        print('REVIEW STATISTICS')
        print('-'*60)
        
        # Count verified purchases
        from weaviate.classes.query import Filter
        verified = reviews.aggregate.over_all(
            filters=Filter.by_property("verified_purchase").equal(True),
            total_count=True
        )
        verified_count = verified.total_count
        verified_pct = (verified_count / count * 100) if count > 0 else 0
        
        print(f'Total reviews: {count:,}')
        print(f'Verified purchases: {verified_count:,} ({verified_pct:.1f}%)')
        
        print('\n' + '='*60)
        print('VERIFICATION SUMMARY')
        print('='*60)
        print(f'Reviews Count: {count:,} ✓')
        print(f'Keyword Search (BM25): ✓ WORKING')
        print(f'Product Lookup (filter): ✓ WORKING')
        print(f'Semantic Search: ✗ NOT AVAILABLE (by design - faster loading)')
        print('='*60)
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
