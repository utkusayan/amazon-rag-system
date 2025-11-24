"""
Weaviate connection utilities.
"""
import weaviate


def connect_to_weaviate(host: str = 'localhost', port: int = 8079, grpc_port: int = 50050) -> weaviate.WeaviateClient:
    """
    Connect to local Weaviate instance.
    
    Args:
        host: Weaviate host
        port: Weaviate HTTP port
        grpc_port: Weaviate gRPC port
    
    Returns:
        weaviate.WeaviateClient: Connected Weaviate client
    """
    print(f"Connecting to Weaviate at {host}:{port} (gRPC: {grpc_port})...")
    
    client = weaviate.connect_to_local(port=port, grpc_port=grpc_port)
    
    if client.is_ready():
        print("✓ Successfully connected to Weaviate!")
        meta = client.get_meta()
        print(f"  Weaviate version: {meta['version']}")
        return client
    else:
        raise ConnectionError(
            f"Failed to connect to Weaviate at {host}:{port}. "
            "Make sure Weaviate is running."
        )


def validate_loaded_data(client: weaviate.WeaviateClient, products_collection: str, reviews_collection: str) -> None:
    """
    Validate that data was loaded correctly into Weaviate.
    
    Args:
        client: Weaviate client instance
        products_collection: Name of products collection
        reviews_collection: Name of reviews collection
    """
    print(f"\n{'='*80}")
    print("VALIDATING LOADED DATA")
    print(f"{'='*80}")
    
    # Check product count
    products = client.collections.get(products_collection)
    product_response = products.aggregate.over_all(total_count=True)
    product_count = product_response.total_count
    print(f"\nProducts collection '{products_collection}':")
    print(f"  Total objects: {product_count:,}")
    
    # Check reviews count
    reviews = client.collections.get(reviews_collection)
    review_response = reviews.aggregate.over_all(total_count=True)
    review_count = review_response.total_count
    print(f"\nReviews collection '{reviews_collection}':")
    print(f"  Total objects: {review_count:,}")
    
    # Sample product
    print(f"\nSample product:")
    result = products.query.fetch_objects(limit=1)
    if result.objects:
        obj = result.objects[0]
        print(f"  Title: {obj.properties.get('title', 'N/A')[:60]}...")
        print(f"  Price: ${obj.properties.get('price')}")
        print(f"  Rating: {obj.properties.get('average_rating')}")
    
    # Sample review
    print(f"\nSample review:")
    result = reviews.query.fetch_objects(limit=1)
    if result.objects:
        obj = result.objects[0]
        print(f"  Rating: {obj.properties.get('rating')}")
        print(f"  Verified: {obj.properties.get('verified_purchase')}")
        print(f"  Text: {obj.properties.get('text', 'N/A')[:80]}...")
    
    # Test semantic search on products
    print(f"\nTest semantic search on products ('comfortable blue dress'):")
    try:
        result = products.query.near_text(query="comfortable blue dress", limit=3)
        print(f"  Found {len(result.objects)} results")
        if result.objects:
            print(f"  Top result: {result.objects[0].properties.get('title', 'N/A')[:60]}...")
    except Exception as e:
        print(f"  Semantic search not available yet (vectorization in progress): {e}")
    
    # Test semantic search on reviews
    print(f"\nTest semantic search on reviews ('great quality fits well'):")
    try:
        result = reviews.query.near_text(query="great quality fits well", limit=3)
        print(f"  Found {len(result.objects)} results")
        if result.objects:
            print(f"  Top result: {result.objects[0].properties.get('text', 'N/A')[:80]}...")
    except Exception as e:
        print(f"  Semantic search not available yet (vectorization in progress): {e}")
    
    print("\n✓ Data validation complete!")
