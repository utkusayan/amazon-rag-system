"""
Test script for product search module.
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src'))

from weaviate_setup import connect_to_weaviate
from config.config import WEAVIATE_CONFIG, PRODUCTS_COLLECTION
from rag import search_products, apply_filters, get_product_by_asin


def test_basic_search():
    """Test basic product search."""
    print("="*80)
    print("TEST 1: Basic Product Search")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    query = "comfortable blue dress"
    print(f"\nSearching for: '{query}'")
    
    products = search_products(client, query, limit=5)
    
    print(f"\nFound {len(products)} products:\n")
    for i, product in enumerate(products, 1):
        print(f"{i}. {product['title'][:60]}...")
        print(f"   Price: ${product['price']:.2f}")
        print(f"   Rating: {product['average_rating']} ({product['rating_number']} reviews)")
        print(f"   ASIN: {product['parent_asin']}\n")
    
    client.close()


def test_filtered_search():
    """Test search with filters."""
    print("="*80)
    print("TEST 2: Filtered Product Search")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    query = "running shoes"
    print(f"\nSearching for: '{query}'")
    print(f"Filters: price $20-$100, rating >= 4.0")
    
    products = apply_filters(
        client,
        query,
        min_price=20.0,
        max_price=100.0,
        min_rating=4.0,
        limit=5
    )
    
    print(f"\nFound {len(products)} products:\n")
    for i, product in enumerate(products, 1):
        print(f"{i}. {product['title'][:60]}...")
        print(f"   Price: ${product['price']:.2f}")
        print(f"   Rating: {product['average_rating']} ({product['rating_number']} reviews)")
        print(f"   Store: {product['store']}\n")
    
    client.close()


def test_get_product():
    """Test getting a specific product by ASIN."""
    print("="*80)
    print("TEST 3: Get Product by ASIN")
    print("="*80)
    
    client = connect_to_weaviate(
        host=WEAVIATE_CONFIG['host'],
        port=WEAVIATE_CONFIG['port'],
        grpc_port=WEAVIATE_CONFIG['grpc_port']
    )
    
    # First search to get an ASIN
    products = search_products(client, "jacket", limit=1)
    
    if products:
        asin = products[0]['parent_asin']
        print(f"\nFetching product: {asin}")
        
        product = get_product_by_asin(client, asin)
        
        if product:
            print(f"\nProduct Details:")
            print(f"  Title: {product['title']}")
            print(f"  Price: ${product['price']:.2f}")
            print(f"  Rating: {product['average_rating']} ({product['rating_number']} reviews)")
            print(f"  Category: {product['main_category']}")
            print(f"  Store: {product['store']}")
            
            features = product['features']
            if features:
                print(f"\n  Features (first 200 chars):")
                print(f"  {features[:200]}...")
    
    client.close()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("PRODUCT SEARCH MODULE TESTS")
    print("="*80 + "\n")
    
    test_basic_search()
    print("\n")
    
    test_filtered_search()
    print("\n")
    
    test_get_product()
    
    print("\n" + "="*80)
    print("ALL TESTS COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
