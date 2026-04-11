"""
Test script for review retrieval module.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from weaviate_setup import connect_to_weaviate
from config.config import WEAVIATE_CONFIG
from rag import (
    search_products,
    get_top_reviews,
    get_reviews_by_rating,
    get_review_summary,
    get_diverse_reviews
)


def test_top_reviews():
    """Test getting top reviews for a product."""
    print("="*80)
    print("TEST 1: Get Top Reviews")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # First search for a product
    products = search_products(client, "running shoes", limit=1)
    
    if products:
        product = products[0]
        print(f"\nProduct: {product['title'][:60]}...")
        print(f"ASIN: {product['parent_asin']}")
        print(f"Rating: {product['average_rating']} ({product['rating_number']} reviews)")
        
        # Get top reviews
        reviews = get_top_reviews(client, product['parent_asin'], limit=5)
        
        print(f"\nTop {len(reviews)} Reviews (sorted by helpful votes):\n")
        for i, review in enumerate(reviews, 1):
            print(f"Review {i}:")
            print(f"  Rating: {review['rating']} ★")
            print(f"  Helpful Votes: {review['helpful_vote']}")
            print(f"  Verified: {review['verified_purchase']}")
            print(f"  Text: {review['text'][:150]}...")
            print()
    
    client.close()


def test_review_summary():
    """Test getting review summary statistics."""
    print("="*80)
    print("TEST 2: Review Summary Statistics")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for a popular product
    products = search_products(client, "jacket", limit=1)
    
    if products:
        product = products[0]
        print(f"\nProduct: {product['title'][:60]}...")
        print(f"ASIN: {product['parent_asin']}")
        
        # Get review summary
        summary = get_review_summary(client, product['parent_asin'])
        
        print(f"\nReview Summary:")
        print(f"  Total Reviews: {summary['total_reviews']:,}")
        print(f"  Average Rating: {summary['average_rating']:.2f}")
        print(f"  Rating Range: {summary['min_rating']} - {summary['max_rating']}")
        print(f"  Avg Helpful Votes: {summary['avg_helpful_votes']:.1f}")
        print(f"  Max Helpful Votes: {summary['max_helpful_votes']}")
    
    client.close()


def test_filtered_reviews():
    """Test getting reviews by rating."""
    print("="*80)
    print("TEST 3: Get High-Rated Reviews")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for a product
    products = search_products(client, "dress", limit=1)
    
    if products:
        product = products[0]
        print(f"\nProduct: {product['title'][:60]}...")
        print(f"ASIN: {product['parent_asin']}")
        
        # Get high-rated reviews only
        reviews = get_reviews_by_rating(
            client,
            product['parent_asin'],
            min_rating=4.5,
            limit=5
        )
        
        print(f"\nHigh-Rated Reviews (>= 4.5 stars): {len(reviews)} found\n")
        for i, review in enumerate(reviews, 1):
            print(f"Review {i}:")
            print(f"  Rating: {review['rating']} ★")
            print(f"  Helpful Votes: {review['helpful_vote']}")
            print(f"  Text: {review['text'][:120]}...")
            print()
    
    client.close()


def test_diverse_reviews():
    """Test getting diverse reviews across ratings."""
    print("="*80)
    print("TEST 4: Get Diverse Reviews")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # Search for a product with many reviews
    products = search_products(client, "shoes", limit=1)
    
    if products:
        product = products[0]
        print(f"\nProduct: {product['title'][:60]}...")
        print(f"ASIN: {product['parent_asin']}")
        
        # Get diverse reviews (mix of high and low ratings)
        reviews = get_diverse_reviews(client, product['parent_asin'], limit=6)
        
        print(f"\nDiverse Reviews (mix of ratings): {len(reviews)} found\n")
        for i, review in enumerate(reviews, 1):
            print(f"Review {i}:")
            print(f"  Rating: {review['rating']} ★")
            print(f"  Helpful Votes: {review['helpful_vote']}")
            print(f"  Text: {review['text'][:120]}...")
            print()
    
    client.close()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("REVIEW RETRIEVAL MODULE TESTS")
    print("="*80 + "\n")
    
    test_top_reviews()
    print("\n")
    
    test_review_summary()
    print("\n")
    
    test_filtered_reviews()
    print("\n")
    
    test_diverse_reviews()
    
    print("\n" + "="*80)
    print("ALL TESTS COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
