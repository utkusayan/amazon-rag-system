"""
Context generator module for RAG system.
Builds formatted context from products and reviews for LLM consumption.
"""
from typing import List, Dict, Any, Tuple


def build_product_context(
    products: List[Dict[str, Any]],
    max_products: int = 3,
    include_features: bool = True
) -> str:
    """
    Build formatted context string from product data.
    
    Args:
        products: List of product dictionaries
        max_products: Maximum number of products to include
        include_features: Whether to include product features
    
    Returns:
        Formatted product context string
    """
    if not products:
        return "No products found."
    
    context_parts = []
    context_parts.append(f"Found {len(products)} product(s):\n")
    
    for i, product in enumerate(products[:max_products], 1):
        context_parts.append(f"\n--- Product {i} ---")
        context_parts.append(f"Title: {product.get('title', 'N/A')}")
        context_parts.append(f"Price: ${product.get('price', 0):.2f}")
        context_parts.append(f"Rating: {product.get('average_rating', 'N/A')} stars ({product.get('rating_number', 0)} reviews)")
        
        if product.get('store'):
            context_parts.append(f"Brand/Store: {product['store']}")
        
        if include_features and product.get('features'):
            features = product['features']
            # Truncate features if too long
            if isinstance(features, str):
                features_text = features[:200] + "..." if len(features) > 200 else features
                context_parts.append(f"Features: {features_text}")
        
        if product.get('description'):
            desc = product['description']
            if isinstance(desc, str):
                desc_text = desc[:150] + "..." if len(desc) > 150 else desc
                context_parts.append(f"Description: {desc_text}")
    
    return "\n".join(context_parts)


def build_review_context(
    reviews: List[Dict[str, Any]],
    max_reviews: int = 5,
    max_review_length: int = 150
) -> str:
    """
    Build formatted context string from review data.
    
    Args:
        reviews: List of review dictionaries
        max_reviews: Maximum number of reviews to include
        max_review_length: Maximum length of each review text
    
    Returns:
        Formatted review context string
    """
    if not reviews:
        return "No reviews available."
    
    context_parts = []
    context_parts.append(f"\nCustomer Reviews ({len(reviews[:max_reviews])} shown):\n")
    
    for i, review in enumerate(reviews[:max_reviews], 1):
        rating = review.get('rating', 'N/A')
        verified = "✓ Verified" if review.get('verified_purchase') else ""
        helpful = review.get('helpful_vote', 0)
        
        context_parts.append(f"\nReview {i}: {rating} ★ {verified}")
        
        if helpful > 0:
            context_parts.append(f"({helpful} found helpful)")
        
        # Include review text (truncated)
        text = review.get('text', '')
        if text:
            truncated_text = text[:max_review_length] + "..." if len(text) > max_review_length else text
            context_parts.append(f"{truncated_text}")
    
    return "\n".join(context_parts)


def combine_context(
    products: List[Dict[str, Any]],
    reviews_by_product: Dict[str, List[Dict[str, Any]]],
    max_products: int = 3,
    max_reviews_per_product: int = 3
) -> str:
    """
    Combine product and review context into a single formatted string.
    
    Args:
        products: List of product dictionaries
        reviews_by_product: Dictionary mapping parent_asin to list of reviews
        max_products: Maximum number of products to include
        max_reviews_per_product: Maximum reviews per product
    
    Returns:
        Combined formatted context string
    """
    if not products:
        return "No products found matching your query."
    
    context_parts = []
    
    for i, product in enumerate(products[:max_products], 1):
        # Product header
        context_parts.append(f"\n{'='*60}")
        context_parts.append(f"PRODUCT {i}")
        context_parts.append(f"{'='*60}")
        
        # Product details
        context_parts.append(f"Title: {product.get('title', 'N/A')}")
        context_parts.append(f"Price: ${product.get('price', 0):.2f}")
        context_parts.append(f"Overall Rating: {product.get('average_rating', 'N/A')} stars ({product.get('rating_number', 0)} reviews)")
        
        if product.get('store'):
            context_parts.append(f"Brand: {product['store']}")
        
        # Features (truncated)
        features = product.get('features', '')
        if features and isinstance(features, str):
            features_text = features[:200] + "..." if len(features) > 200 else features
            context_parts.append(f"\nKey Features:\n{features_text}")
        
        # Reviews for this product
        parent_asin = product.get('parent_asin')
        if parent_asin and parent_asin in reviews_by_product:
            reviews = reviews_by_product[parent_asin][:max_reviews_per_product]
            
            if reviews:
                context_parts.append(f"\nTop Customer Reviews ({len(reviews)}):")
                
                for j, review in enumerate(reviews, 1):
                    rating = review.get('rating', 'N/A')
                    verified = " [Verified Purchase]" if review.get('verified_purchase') else ""
                    helpful = review.get('helpful_vote', 0)
                    
                    review_header = f"\n  Review {j}: {rating} ★{verified}"
                    if helpful > 0:
                        review_header += f" ({helpful} helpful)"
                    context_parts.append(review_header)
                    
                    text = review.get('text', '')
                    if text:
                        truncated = text[:120] + "..." if len(text) > 120 else text
                        context_parts.append(f"  \"{truncated}\"")
    
    return "\n".join(context_parts)


def estimate_token_count(text: str) -> int:
    """
    Estimate token count for text (rough approximation: chars / 4).
    
    Args:
        text: Input text string
    
    Returns:
        Estimated token count
    """
    return len(text) // 4


def truncate_context_to_tokens(
    context: str,
    max_tokens: int = 500
) -> str:
    """
    Truncate context to fit within token limit.
    
    Args:
        context: Full context string
        max_tokens: Maximum allowed tokens
    
    Returns:
        Truncated context string
    """
    estimated_tokens = estimate_token_count(context)
    
    if estimated_tokens <= max_tokens:
        return context
    
    # Calculate character limit (tokens * 4)
    char_limit = max_tokens * 4
    
    # Truncate and add indicator
    truncated = context[:char_limit]
    
    # Try to cut at a sentence boundary
    last_period = truncated.rfind('.')
    if last_period > char_limit * 0.8:  # If we can find a period in last 20%
        truncated = truncated[:last_period + 1]
    
    return truncated + "\n\n[Context truncated to fit token limit]"


def build_compact_context(
    products: List[Dict[str, Any]],
    reviews_by_product: Dict[str, List[Dict[str, Any]]],
    max_tokens: int = 500
) -> Tuple[str, int]:
    """
    Build compact context optimized for token limits.
    
    Args:
        products: List of product dictionaries
        reviews_by_product: Dictionary mapping parent_asin to reviews
        max_tokens: Maximum token limit
    
    Returns:
        Tuple of (context_string, estimated_token_count)
    """
    context_parts = []
    
    # Start with most important product
    if products:
        product = products[0]
        context_parts.append(f"Product: {product.get('title', 'N/A')}")
        context_parts.append(f"Price: ${product.get('price', 0):.2f} | Rating: {product.get('average_rating', 'N/A')}★")
        
        # Add top review
        parent_asin = product.get('parent_asin')
        if parent_asin and parent_asin in reviews_by_product:
            reviews = reviews_by_product[parent_asin]
            if reviews:
                top_review = reviews[0]
                text = top_review.get('text', '')[:100]
                context_parts.append(f"Top Review ({top_review.get('rating')}★): {text}...")
    
    # Add more products if token budget allows
    current_context = "\n".join(context_parts)
    current_tokens = estimate_token_count(current_context)
    
    for i, product in enumerate(products[1:3], 2):  # Products 2-3
        if current_tokens >= max_tokens * 0.8:  # Stop at 80% of limit
            break
        
        product_snippet = f"\n\nProduct {i}: {product.get('title', 'N/A')[:50]}... (${product.get('price', 0):.2f})"
        snippet_tokens = estimate_token_count(product_snippet)
        
        if current_tokens + snippet_tokens <= max_tokens:
            context_parts.append(product_snippet)
            current_tokens += snippet_tokens
    
    final_context = "\n".join(context_parts)
    final_tokens = estimate_token_count(final_context)
    
    return final_context, final_tokens


def build_review_focused_context(
    reviews: List[Dict[str, Any]],
    products: List[Dict[str, Any]],
    reviews_by_product: Dict[str, List[Dict[str, Any]]],
    query_type: str = 'experience',
    detected_aspect: str = None,
    max_reviews_total: int = 15,
    max_review_length: int = 200
) -> str:
    """
    Build context emphasizing customer reviews for experience queries.
    
    This context format prioritizes review content over product details,
    suitable for queries like "Is it comfortable?", "Does it run small?",
    "How's the quality?", "Is it durable?"
    
    Args:
        reviews: List of relevant reviews (already searched/sorted)
        products: List of products corresponding to reviews
        reviews_by_product: Dictionary mapping ASIN to reviews
        query_type: 'experience' (covers all attribute questions)
        detected_aspect: Specific aspect if detected (comfort, fit, durability, etc.)
        max_reviews_total: Maximum total reviews to include
        max_review_length: Maximum characters per review text
    
    Returns:
        Formatted context string emphasizing reviews
    """
    context_parts = []
    
    # Header based on detected aspect
    if detected_aspect:
        context_parts.append(f"=== Customer Feedback on {detected_aspect.upper()} ===")
        context_parts.append(f"Showing reviews that mention {detected_aspect}.\n")
    else:
        context_parts.append("=== Customer Experiences ===")
        context_parts.append("Based on verified customer reviews:\n")
    
    # Build product sections with their reviews
    reviews_shown = 0
    
    for product in products:
        if reviews_shown >= max_reviews_total:
            break
        
        asin = product.get('parent_asin')
        product_reviews = reviews_by_product.get(asin, [])
        
        if not product_reviews:
            continue
        
        # Product header (brief)
        context_parts.append(f"\n--- {product.get('title', 'Unknown')[:60]}... ---")
        context_parts.append(f"${product.get('price', 0):.2f} | {product.get('average_rating', 'N/A')}★ overall")
        context_parts.append(f"ID: {asin}")
        
        # Reviews for this product
        context_parts.append("Customer Reviews:")
        
        for i, review in enumerate(product_reviews[:5], 1):  # Max 5 per product
            if reviews_shown >= max_reviews_total:
                break
            
            rating = review.get('rating', 'N/A')
            text = review.get('text', '')
            if len(text) > max_review_length:
                text = text[:max_review_length] + "..."
            
            verified = " [Verified]" if review.get('verified_purchase') else ""
            helpful = review.get('helpful_vote', 0)
            helpful_text = f" ({helpful} helpful)" if helpful > 0 else ""
            
            context_parts.append(f"  • {rating}★{verified}{helpful_text}: \"{text}\"")
            reviews_shown += 1
        
        context_parts.append("")  # Empty line between products
    
    return "\n".join(context_parts)


def build_aspect_summary_context(
    aspect: str,
    products: List[Dict[str, Any]],
    reviews_by_product: Dict[str, List[Dict[str, Any]]],
    max_products: int = 3
) -> str:
    """
    Build a summarized context for aspect-specific queries.
    
    Groups feedback by aspect sentiment (positive/negative) for easier LLM processing.
    
    Args:
        aspect: The aspect being queried (comfort, fit, durability, etc.)
        products: List of products
        reviews_by_product: Reviews grouped by product ASIN
        max_products: Maximum products to include
    
    Returns:
        Formatted context with aspect-focused summary
    """
    context_parts = []
    context_parts.append(f"=== {aspect.upper()} Analysis ===\n")
    
    for i, product in enumerate(products[:max_products], 1):
        asin = product.get('parent_asin')
        reviews = reviews_by_product.get(asin, [])
        
        if not reviews:
            continue
        
        context_parts.append(f"Product {i}: {product.get('title', 'Unknown')[:50]}...")
        context_parts.append(f"Price: ${product.get('price', 0):.2f} | Rating: {product.get('average_rating', 'N/A')}★")
        
        # Separate positive and negative feedback
        positive_feedback = []
        negative_feedback = []
        
        for review in reviews[:5]:
            text = review.get('text', '')[:150]
            rating = review.get('rating', 3)
            
            if rating >= 4:
                positive_feedback.append(f"  + \"{text}...\" ({rating}★)")
            else:
                negative_feedback.append(f"  - \"{text}...\" ({rating}★)")
        
        if positive_feedback:
            context_parts.append(f"\nPositive on {aspect}:")
            context_parts.extend(positive_feedback[:2])
        
        if negative_feedback:
            context_parts.append(f"\nNegative on {aspect}:")
            context_parts.extend(negative_feedback[:2])
        
        context_parts.append("")
    
    return "\n".join(context_parts)
