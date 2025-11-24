"""
Weaviate schema definitions for Amazon Reviews collections.
"""
import weaviate
from weaviate.classes.config import Property, DataType, Configure, VectorDistances
from typing import Optional


def create_products_collection(client: weaviate.WeaviateClient, collection_name: str = "AmazonProducts") -> None:
    """
    Create the products collection in Weaviate with Amazon schema.
    
    Args:
        client: Weaviate client instance
        collection_name: Name of the collection to create
    """
    # Delete if exists
    if client.collections.exists(collection_name):
        print(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    print(f"Creating collection: {collection_name}")
    
    client.collections.create(
        name=collection_name,
        vectorizer_config=Configure.Vectorizer.none(),  # We'll use default vectorization
        properties=[
            Property(
                name="parent_asin",
                data_type=DataType.TEXT,
                description="Parent ASIN identifier"
            ),
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="Product title"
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
                description="Main product category"
            ),
            Property(
                name="store",
                data_type=DataType.TEXT,
                description="Store name"
            ),
            Property(
                name="features",
                data_type=DataType.TEXT,
                description="Product features concatenated"
            ),
            Property(
                name="description",
                data_type=DataType.TEXT,
                description="Product description concatenated"
            ),
            Property(
                name="details",
                data_type=DataType.TEXT,
                description="Product details as JSON string"
            ),
        ]
    )
    
    print(f"✓ Collection '{collection_name}' created successfully!")


def create_reviews_collection(client: weaviate.WeaviateClient, collection_name: str = "AmazonReviews") -> None:
    """
    Create the reviews collection in Weaviate with Amazon schema.
    
    Args:
        client: Weaviate client instance
        collection_name: Name of the collection to create
    """
    # Delete if exists
    if client.collections.exists(collection_name):
        print(f"Deleting existing collection: {collection_name}")
        client.collections.delete(collection_name)
    
    print(f"Creating collection: {collection_name}")
    
    client.collections.create(
        name=collection_name,
        vectorizer_config=Configure.Vectorizer.none(),  # We'll use default vectorization
        properties=[
            Property(
                name="parent_asin",
                data_type=DataType.TEXT,
                description="Parent ASIN linking to product"
            ),
            Property(
                name="asin",
                data_type=DataType.TEXT,
                description="Specific product ASIN"
            ),
            Property(
                name="user_id",
                data_type=DataType.TEXT,
                description="User identifier"
            ),
            Property(
                name="rating",
                data_type=DataType.NUMBER,
                description="Review rating (1-5)"
            ),
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="Review title"
            ),
            Property(
                name="text",
                data_type=DataType.TEXT,
                description="Review text content"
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
    
    print(f"✓ Collection '{collection_name}' created successfully!")


def setup_weaviate_collections(client: weaviate.WeaviateClient) -> None:
    """
    Set up both products and reviews collections in Weaviate.
    
    Args:
        client: Weaviate client instance
    """
    print("="*80)
    print("SETTING UP WEAVIATE COLLECTIONS")
    print("="*80)
    
    create_products_collection(client)
    create_reviews_collection(client)
    
    print("\n✓ All collections created successfully!")
    
    # List all collections
    collections = client.collections.list_all()
    print(f"\nAvailable collections: {list(collections.keys())}")
