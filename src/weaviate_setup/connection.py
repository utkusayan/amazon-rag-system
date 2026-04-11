"""
Weaviate connection utilities.
"""
import logging
import weaviate

# Module logger
logger = logging.getLogger(__name__)


def connect_to_weaviate(host: str = 'localhost', port: int = 8079, grpc_port: int = 50051) -> weaviate.WeaviateClient:
    """
    Connect to local Weaviate instance.
    
    Args:
        host: Weaviate host
        port: Weaviate HTTP port
        grpc_port: Weaviate gRPC port
    
    Returns:
        weaviate.WeaviateClient: Connected Weaviate client
    """
    logger.info(f"Connecting to Weaviate at {host}:{port} (gRPC: {grpc_port})...")
    
    client = weaviate.connect_to_local(port=port, grpc_port=grpc_port)
    
    if client.is_ready():
        logger.info("✓ Successfully connected to Weaviate!")
        meta = client.get_meta()
        logger.info(f"  Weaviate version: {meta['version']}")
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
    logger.info("=" * 80)
    logger.info("VALIDATING LOADED DATA")
    logger.info("=" * 80)
    
    # Check product count
    products = client.collections.get(products_collection)
    product_response = products.aggregate.over_all(total_count=True)
    product_count = product_response.total_count
    logger.info(f"Products collection '{products_collection}': {product_count:,} objects")
    
    # Check reviews count
    reviews = client.collections.get(reviews_collection)
    review_response = reviews.aggregate.over_all(total_count=True)
    review_count = review_response.total_count
    logger.info(f"Reviews collection '{reviews_collection}': {review_count:,} objects")
    
    # Sample product
    logger.info("Sample product:")
    result = products.query.fetch_objects(limit=1)
    if result.objects:
        obj = result.objects[0]
        logger.info(f"  Title: {obj.properties.get('title', 'N/A')[:60]}...")
        logger.info(f"  Price: ${obj.properties.get('price')}")
        logger.info(f"  Rating: {obj.properties.get('average_rating')}")
    
    # Sample review
    logger.info("Sample review:")
    result = reviews.query.fetch_objects(limit=1)
    if result.objects:
        obj = result.objects[0]
        logger.info(f"  Rating: {obj.properties.get('rating')}")
        logger.info(f"  Verified: {obj.properties.get('verified_purchase')}")
        logger.info(f"  Text: {obj.properties.get('text', 'N/A')[:80]}...")
    
    # Test semantic search on products
    logger.info("Test semantic search on products ('comfortable blue dress'):")
    try:
        result = products.query.near_text(query="comfortable blue dress", limit=3)
        logger.info(f"  Found {len(result.objects)} results")
        if result.objects:
            logger.info(f"  Top result: {result.objects[0].properties.get('title', 'N/A')[:60]}...")
    except Exception as e:
        logger.warning(f"  Semantic search not available yet (vectorization in progress): {e}")
    
    # Test semantic search on reviews
    logger.info("Test semantic search on reviews ('great quality fits well'):")
    try:
        result = reviews.query.near_text(query="great quality fits well", limit=3)
        logger.info(f"  Found {len(result.objects)} results")
        if result.objects:
            logger.info(f"  Top result: {result.objects[0].properties.get('text', 'N/A')[:80]}...")
    except Exception as e:
        logger.warning(f"  Semantic search not available yet (vectorization in progress): {e}")
    
    logger.info("✓ Data validation complete!")
