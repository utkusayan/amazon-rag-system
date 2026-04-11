"""
Script to view and explore Weaviate data interactively.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from weaviate_setup import connect_to_weaviate
from config.config import WEAVIATE_CONFIG, PRODUCTS_COLLECTION, REVIEWS_COLLECTION
import json


def view_products(client, limit=10):
    """View sample products."""
    print("\n" + "="*80)
    print(f"VIEWING {limit} PRODUCTS")
    print("="*80)
    
    products = client.collections.get(PRODUCTS_COLLECTION)
    result = products.query.fetch_objects(limit=limit)
    
    for i, obj in enumerate(result.objects, 1):
        props = obj.properties
        print(f"\n--- Product {i} ---")
        print(f"Parent ASIN: {props.get('parent_asin')}")
        print(f"Title: {props.get('title', 'N/A')}")
        print(f"Price: ${props.get('price', 0):.2f}")
        print(f"Rating: {props.get('average_rating')} ({props.get('rating_number')} reviews)")
        print(f"Category: {props.get('main_category', 'N/A')}")
        print(f"Store: {props.get('store', 'N/A')}")
        
        features = props.get('features', '')
        if features:
            features_list = features.split('\n')[:3] if isinstance(features, str) else []
            if features_list:
                print(f"Features: {', '.join(features_list)}")


def view_reviews(client, limit=10):
    """View sample reviews."""
    print("\n" + "="*80)
    print(f"VIEWING {limit} REVIEWS")
    print("="*80)
    
    reviews = client.collections.get(REVIEWS_COLLECTION)
    result = reviews.query.fetch_objects(limit=limit)
    
    for i, obj in enumerate(result.objects, 1):
        props = obj.properties
        print(f"\n--- Review {i} ---")
        print(f"Parent ASIN: {props.get('parent_asin')}")
        print(f"Rating: {props.get('rating')} ★")
        print(f"Verified Purchase: {props.get('verified_purchase')}")
        print(f"Helpful Votes: {props.get('helpful_vote', 0)}")
        print(f"Title: {props.get('review_title', 'N/A')}")
        print(f"Text: {props.get('text', '')[:200]}...")


def view_product_with_reviews(client, parent_asin=None):
    """View a specific product with its reviews."""
    print("\n" + "="*80)
    print("VIEWING PRODUCT WITH REVIEWS")
    print("="*80)
    
    products = client.collections.get(PRODUCTS_COLLECTION)
    
    # If no ASIN provided, get a random product
    if not parent_asin:
        result = products.query.fetch_objects(limit=1)
        if result.objects:
            parent_asin = result.objects[0].properties.get('parent_asin')
        else:
            print("No products found!")
            return
    
    # Get product
    from weaviate.classes.query import Filter
    result = products.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin),
        limit=1
    )
    
    if not result.objects:
        print(f"Product {parent_asin} not found!")
        return
    
    product = result.objects[0].properties
    print(f"\n--- PRODUCT ---")
    print(f"Parent ASIN: {product.get('parent_asin')}")
    print(f"Title: {product.get('title')}")
    print(f"Price: ${product.get('price', 0):.2f}")
    print(f"Rating: {product.get('average_rating')} ({product.get('rating_number')} reviews)")
    
    # Get reviews for this product
    reviews = client.collections.get(REVIEWS_COLLECTION)
    review_result = reviews.query.fetch_objects(
        filters=Filter.by_property("parent_asin").equal(parent_asin),
        limit=10
    )
    
    print(f"\n--- REVIEWS ({len(review_result.objects)} shown) ---")
    for i, obj in enumerate(review_result.objects, 1):
        props = obj.properties
        print(f"\nReview {i}:")
        print(f"  Rating: {props.get('rating')} ★")
        print(f"  Verified: {props.get('verified_purchase')}")
        print(f"  Helpful: {props.get('helpful_vote', 0)} votes")
        print(f"  Text: {props.get('text', '')[:150]}...")


def search_products(client, query_text, limit=5):
    """Search products by title or description."""
    print("\n" + "="*80)
    print(f"SEARCHING PRODUCTS: '{query_text}'")
    print("="*80)
    
    products = client.collections.get(PRODUCTS_COLLECTION)
    
    # BM25 keyword search (works without vectorization)
    result = products.query.bm25(
        query=query_text,
        limit=limit
    )
    
    print(f"\nFound {len(result.objects)} results:")
    for i, obj in enumerate(result.objects, 1):
        props = obj.properties
        print(f"\n{i}. {props.get('title', 'N/A')}")
        print(f"   Price: ${props.get('price', 0):.2f}")
        print(f"   Rating: {props.get('average_rating')} ({props.get('rating_number')} reviews)")
        print(f"   ASIN: {props.get('parent_asin')}")


def filter_products_by_rating(client, min_rating=4.0, limit=10):
    """Filter products by minimum rating."""
    print("\n" + "="*80)
    print(f"PRODUCTS WITH RATING >= {min_rating}")
    print("="*80)
    
    products = client.collections.get(PRODUCTS_COLLECTION)
    
    from weaviate.classes.query import Filter
    result = products.query.fetch_objects(
        filters=Filter.by_property("average_rating").greater_or_equal(min_rating),
        limit=limit
    )
    
    print(f"\nFound {len(result.objects)} products:")
    for i, obj in enumerate(result.objects, 1):
        props = obj.properties
        print(f"\n{i}. {props.get('title', 'N/A')[:60]}...")
        print(f"   Price: ${props.get('price', 0):.2f}")
        print(f"   Rating: {props.get('average_rating')} ★ ({props.get('rating_number')} reviews)")


def get_statistics(client):
    """Get statistics about the data."""
    print("\n" + "="*80)
    print("DATABASE STATISTICS")
    print("="*80)
    
    from weaviate.classes.aggregate import Metrics
    
    # Products stats
    products = client.collections.get(PRODUCTS_COLLECTION)
    product_agg = products.aggregate.over_all(
        total_count=True,
        return_metrics=[
            Metrics("price").number(mean=True, maximum=True, minimum=True),
            Metrics("average_rating").number(mean=True),
            Metrics("rating_number").number(mean=True)
        ]
    )
    
    print(f"\n--- PRODUCTS ---")
    print(f"Total: {product_agg.total_count:,}")
    if product_agg.properties:
        price_metrics = product_agg.properties.get('price')
        rating_metrics = product_agg.properties.get('average_rating')
        count_metrics = product_agg.properties.get('rating_number')
        
        if price_metrics:
            print(f"Average Price: ${price_metrics.mean:.2f}")
            print(f"Price Range: ${price_metrics.minimum:.2f} - ${price_metrics.maximum:.2f}")
        if rating_metrics:
            print(f"Average Rating: {rating_metrics.mean:.2f}")
        if count_metrics:
            print(f"Average Review Count: {count_metrics.mean:.1f}")
    
    # Reviews stats
    reviews = client.collections.get(REVIEWS_COLLECTION)
    review_agg = reviews.aggregate.over_all(
        total_count=True,
        return_metrics=[
            Metrics("rating").number(mean=True),
            Metrics("helpful_vote").number(mean=True, maximum=True)
        ]
    )
    
    print(f"\n--- REVIEWS ---")
    print(f"Total: {review_agg.total_count:,}")
    if review_agg.properties:
        rating_metrics = review_agg.properties.get('rating')
        helpful_metrics = review_agg.properties.get('helpful_vote')
        
        if rating_metrics:
            print(f"Average Rating: {rating_metrics.mean:.2f}")
        if helpful_metrics:
            print(f"Average Helpful Votes: {helpful_metrics.mean:.1f}")
            print(f"Max Helpful Votes: {helpful_metrics.maximum}")


def main():
    """Interactive data viewer."""
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    print("="*80)
    print("WEAVIATE DATA VIEWER")
    print("="*80)
    
    while True:
        print("\n" + "="*80)
        print("OPTIONS:")
        print("  1. View sample products")
        print("  2. View sample reviews")
        print("  3. View product with its reviews")
        print("  4. Search products by keyword")
        print("  5. Filter products by rating")
        print("  6. Get database statistics")
        print("  7. Exit")
        print("="*80)
        
        choice = input("\nEnter choice (1-7): ").strip()
        
        if choice == '1':
            limit = input("How many products to view? (default 10): ").strip()
            limit = int(limit) if limit else 10
            view_products(client, limit)
        
        elif choice == '2':
            limit = input("How many reviews to view? (default 10): ").strip()
            limit = int(limit) if limit else 10
            view_reviews(client, limit)
        
        elif choice == '3':
            asin = input("Enter parent_asin (or press Enter for random): ").strip()
            asin = asin if asin else None
            view_product_with_reviews(client, asin)
        
        elif choice == '4':
            query = input("Enter search query: ").strip()
            if query:
                search_products(client, query)
        
        elif choice == '5':
            rating = input("Enter minimum rating (default 4.0): ").strip()
            rating = float(rating) if rating else 4.0
            filter_products_by_rating(client, rating)
        
        elif choice == '6':
            get_statistics(client)
        
        elif choice == '7':
            print("\nExiting...")
            break
        
        else:
            print("Invalid choice!")
    
    client.close()


if __name__ == "__main__":
    main()
