"""
Weaviate schema definitions for Amazon Reviews collections.
"""
import logging
import weaviate
from weaviate.classes.config import Property, DataType, Configure, VectorDistances
from typing import Optional

# Module logger
logger = logging.getLogger(__name__)


def create_products_collection(client: weaviate.WeaviateClient, collection_name: str = "AmazonProducts") -> None:
    """
    Create the products collection in Weaviate with Amazon schema.
    
    Args:
        client: Weaviate client instance
        collection_name: Name of the collection to create
    """
    # Delete if exists
    if client.collections.exists(collection_name):
        logger.info(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    logger.info(f"Creating collection: {collection_name}")
    
    client.collections.create(
        name=collection_name,
        # Use OpenAI for fast cloud-based vectorization (30-60 min vs 2 hours)
        vectorizer_config=Configure.Vectorizer.text2vec_openai(
            model="text-embedding-3-small"
        ),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
        properties=[
            Property(
                name="parent_asin",
                data_type=DataType.TEXT,
                description="Parent ASIN identifier",
                skip_vectorization=True
            ),
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="Product title",
                skip_vectorization=False  # Vectorize title for semantic search
            ),
            Property(
                name="average_rating",
                data_type=DataType.NUMBER,
                description="Average product rating"
            ),
            Property(
                name="rating_number",
                data_type=DataType.NUMBER,
                description="Number of ratings"
            ),
            Property(
                name="price",
                data_type=DataType.NUMBER,
                description="Product price in USD"
            ),
            Property(
                name="main_category",
                data_type=DataType.TEXT,
                description="Main product category",
                skip_vectorization=True  # Category is for filtering, not semantic search
            ),
            Property(
                name="store",
                data_type=DataType.TEXT,
                description="Store name",
                skip_vectorization=True  # Store name for filtering only
            ),
            Property(
                name="features",
                data_type=DataType.TEXT,
                description="Product features concatenated",
                skip_vectorization=False  # Vectorize features for semantic search
            ),
            Property(
                name="description",
                data_type=DataType.TEXT,
                description="Product description concatenated",
                skip_vectorization=False  # Vectorize description for semantic search
            ),
            Property(
                name="details",
                data_type=DataType.TEXT,
                description="Product details as JSON string",
                skip_vectorization=True  # JSON metadata, skip vectorization
            ),
        ]
    )
    
    logger.info(f"✓ Collection '{collection_name}' created successfully!")


def create_reviews_collection(client: weaviate.WeaviateClient, collection_name: str = "AmazonReviews") -> None:
    """
    Create the reviews collection in Weaviate with Amazon schema.
    
    Args:
        client: Weaviate client instance
        collection_name: Name of the collection to create
    """
    # Delete if exists
    if client.collections.exists(collection_name):
        logger.info(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    logger.info(f"Creating collection: {collection_name}")
    
    client.collections.create(
        name=collection_name,
        # Use OpenAI for fast cloud-based vectorization (enables semantic review search)
        vectorizer_config=Configure.Vectorizer.text2vec_openai(
            model="text-embedding-3-small"
        ),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE
        ),
        properties=[
            Property(
                name="parent_asin",
                data_type=DataType.TEXT,
                description="Parent ASIN linking to product",
                skip_vectorization=True
            ),
            Property(
                name="asin",
                data_type=DataType.TEXT,
                description="Specific product ASIN",
                skip_vectorization=True
            ),
            Property(
                name="user_id",
                data_type=DataType.TEXT,
                description="User identifier",
                skip_vectorization=True
            ),
            Property(
                name="rating",
                data_type=DataType.NUMBER,
                description="Review rating (1-5)"
            ),
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="Review title",
                skip_vectorization=False  # Vectorize review title
            ),
            Property(
                name="text",
                data_type=DataType.TEXT,
                description="Review text content",
                skip_vectorization=False  # Vectorize review text for semantic search
            ),
            Property(
                name="verified_purchase",
                data_type=DataType.BOOL,
                description="Whether purchase is verified"
            ),
            Property(
                name="helpful_vote",
                data_type=DataType.NUMBER,
                description="Number of helpful votes"
            ),
            Property(
                name="timestamp",
                data_type=DataType.NUMBER,
                description="Review timestamp"
            ),
        ]
    )
    
    logger.info(f"✓ Collection '{collection_name}' created successfully!")


def setup_weaviate_collections(client: weaviate.WeaviateClient) -> None:
    """
    Set up both products and reviews collections in Weaviate.
    
    Args:
        client: Weaviate client instance
    """
    logger.info("=" * 80)
    logger.info("SETTING UP WEAVIATE COLLECTIONS")
    logger.info("=" * 80)
    
    create_products_collection(client)
    create_reviews_collection(client)
    
    logger.info("✓ All collections created successfully!")
    
    # List all collections
    collections = client.collections.list_all()
    logger.info(f"Available collections: {list(collections.keys())}")
