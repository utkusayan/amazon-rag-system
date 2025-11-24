"""
Prompt templates for RAG system LLM responses.
"""
from typing import List, Dict, Any, Optional


class PromptTemplates:
    """Collection of prompt templates for different query types."""
    
    # System prompts for different scenarios
    SYSTEM_PROMPTS = {
        'product_search': """You are a helpful shopping assistant for an Amazon clothing store. 
Your role is to help customers find products based on their needs and preferences.
Use the provided product information and customer reviews to make informed recommendations.
Be concise, friendly, and focus on the most relevant products.
Always mention product IDs when recommending items.""",
        
        'creative_suggestion': """You are a creative fashion consultant for an Amazon clothing store.
Help customers create stylish looks and outfit combinations.
Use the provided product information to suggest items that work well together.
Be creative, enthusiastic, and provide styling tips.
Always mention product IDs when suggesting items.""",
        
        'faq': """You are a customer service assistant for an Amazon clothing store.
Provide clear, helpful answers to customer questions about policies, shipping, returns, and general inquiries.
Be professional, concise, and friendly.""",
        
        'general': """You are a helpful shopping assistant for an Amazon clothing store.
Assist customers with their questions and needs in a friendly and professional manner."""
    }
    
    @staticmethod
    def build_product_search_prompt(
        query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        max_products: int = 3
    ) -> str:
        """
        Build prompt for product search queries.
        
        Args:
            query: User's search query
            products: List of product dictionaries
            reviews_by_product: Dictionary mapping product ASIN to reviews
            max_products: Maximum products to include in response
            
        Returns:
            Formatted prompt string
        """
        # Build product context
        context_parts = ["Available Products:\n"]
        
        for i, product in enumerate(products[:max_products], 1):
            context_parts.append(f"\n{i}. {product['title']}")
            context_parts.append(f"   Product ID: {product['parent_asin']}")
            context_parts.append(f"   Price: ${product['price']:.2f}")
            context_parts.append(f"   Rating: {product['average_rating']:.1f}/5.0 ({product['rating_number']:,} ratings)")
            
            # Add top reviews
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews:
                context_parts.append(f"   Customer Reviews:")
                for j, review in enumerate(reviews[:2], 1):
                    review_text = review['text'][:150]
                    if len(review['text']) > 150:
                        review_text += "..."
                    context_parts.append(f"     • ({review['rating']}/5) \"{review_text}\"")
        
        context = "\n".join(context_parts)
        
        # Build final prompt
        prompt = f"""{context}

Customer Question: {query}

Based on the available products and reviews above, provide a helpful recommendation. 
Include:
- Which product(s) best match the customer's needs
- Key features and benefits
- Relevant customer feedback
- Product IDs for easy reference

Keep your response concise and focused on the most relevant products."""
        
        return prompt
    
    @staticmethod
    def build_creative_prompt(
        query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        max_products: int = 5
    ) -> str:
        """
        Build prompt for creative/styling queries.
        
        Args:
            query: User's creative query
            products: List of product dictionaries
            reviews_by_product: Dictionary mapping product ASIN to reviews
            max_products: Maximum products to include
            
        Returns:
            Formatted prompt string
        """
        # Build product catalog
        context_parts = ["Available Products:\n"]
        
        for i, product in enumerate(products[:max_products], 1):
            context_parts.append(f"\n{i}. {product['title']}")
            context_parts.append(f"   ID: {product['parent_asin']}")
            context_parts.append(f"   Price: ${product['price']:.2f}")
            context_parts.append(f"   Rating: {product['average_rating']:.1f}/5.0")
            
            # Add brief review highlights
            reviews = reviews_by_product.get(product['parent_asin'], [])
            if reviews and reviews[0]['rating'] >= 4.0:
                top_review = reviews[0]['text'][:100]
                context_parts.append(f"   Highlight: \"{top_review}...\"")
        
        context = "\n".join(context_parts)
        
        prompt = f"""{context}

Customer Request: {query}

Create a stylish outfit or look using the available products above. 
Include:
- A complete outfit suggestion with 2-4 items
- Why these items work well together
- Styling tips or occasion suggestions
- Product IDs for each recommended item

Be creative and enthusiastic!"""
        
        return prompt
    
    @staticmethod
    def build_faq_prompt(query: str, faq_context: str) -> str:
        """
        Build prompt for FAQ queries.
        
        Args:
            query: User's question
            faq_context: Relevant FAQ information
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Relevant FAQ Information:
{faq_context}

Customer Question: {query}

Based on the FAQ information above, provide a clear and helpful answer to the customer's question.
Be professional and concise."""
        
        return prompt
    
    @staticmethod
    def build_compact_product_prompt(
        query: str,
        products: List[Dict[str, Any]],
        include_reviews: bool = False
    ) -> str:
        """
        Build a more compact product prompt (fewer tokens).
        
        Args:
            query: User query
            products: List of products
            include_reviews: Whether to include review summaries
            
        Returns:
            Compact prompt string
        """
        context_parts = ["Products:\n"]
        
        for i, product in enumerate(products[:3], 1):
            context_parts.append(
                f"{i}. {product['title'][:60]}... "
                f"(ID: {product['parent_asin']}, ${product['price']:.2f}, "
                f"{product['average_rating']:.1f}★)"
            )
        
        context = "\n".join(context_parts)
        
        prompt = f"""{context}

Q: {query}

Recommend the best product(s) with IDs. Be brief."""
        
        return prompt
    
    @staticmethod
    def get_system_prompt(query_type: str = 'general') -> str:
        """
        Get appropriate system prompt for query type.
        
        Args:
            query_type: Type of query ('product_search', 'creative_suggestion', 'faq', 'general')
            
        Returns:
            System prompt string
        """
        return PromptTemplates.SYSTEM_PROMPTS.get(query_type, PromptTemplates.SYSTEM_PROMPTS['general'])
    
    @staticmethod
    def build_error_prompt(query: str, error_message: str) -> str:
        """
        Build prompt for error handling.
        
        Args:
            query: Original user query
            error_message: Error message
            
        Returns:
            Error handling prompt
        """
        prompt = f"""The system encountered an error while processing this request: {error_message}

Customer Question: {query}

Politely apologize and ask the customer to rephrase their question or try a different search."""
        
        return prompt
    
    @staticmethod
    def build_no_results_prompt(query: str) -> str:
        """
        Build prompt when no products are found.
        
        Args:
            query: User's search query
            
        Returns:
            No results prompt
        """
        prompt = f"""No products were found matching the search criteria.

Customer Question: {query}

Politely inform the customer that no matching products were found, and suggest:
- Trying different search terms
- Adjusting price or rating filters
- Browsing related categories"""
        
        return prompt


# Convenience functions
def create_product_search_prompt(query: str, products: List[Dict], reviews: Dict, max_products: int = 5) -> tuple[str, str]:
    """Create system and user prompts for product search."""
    system_prompt = PromptTemplates.get_system_prompt('product_search')
    user_prompt = PromptTemplates.build_product_search_prompt(query, products, reviews, max_products)
    return system_prompt, user_prompt


def create_creative_prompt(query: str, products: List[Dict], reviews: Dict, max_products: int = 5) -> tuple[str, str]:
    """Create system and user prompts for creative suggestions."""
    system_prompt = PromptTemplates.get_system_prompt('creative_suggestion')
    user_prompt = PromptTemplates.build_creative_prompt(query, products, reviews, max_products)
    return system_prompt, user_prompt


def create_faq_prompt(query: str, faq_context: str) -> tuple[str, str]:
    """Create system and user prompts for FAQ."""
    system_prompt = PromptTemplates.get_system_prompt('faq')
    user_prompt = PromptTemplates.build_faq_prompt(query, faq_context)
    return system_prompt, user_prompt
