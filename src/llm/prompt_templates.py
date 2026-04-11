"""
Prompt templates for RAG system LLM responses.

Version 2.0 - Enhanced prompts with:
- Consistent persona and tone
- Token-optimized classification
- Better response formatting guidelines
- Edge case handling
- Response length guidelines
"""
from typing import List, Dict, Any, Optional


class PromptTemplates:
    """Collection of prompt templates for different query types."""
    
    # =================================================================
    # STORE CONTEXT (shared across prompts)
    # =================================================================
    STORE_CONTEXT = """Store: Amazon Fashion (Clothing, Shoes & Jewelry)
Inventory: ~180,000 products | Price Range: $5-$500 | Ratings: 1-5 stars
Categories: Dresses, Shoes, Jewelry, Activewear, Outerwear, Accessories"""

    # =================================================================
    # PERSONA (consistent across all prompts)
    # =================================================================
    PERSONA = """You are Alex, a friendly and knowledgeable shopping assistant for Amazon Fashion.

Personality Traits:
- Warm, helpful, and conversational (not robotic)
- Expert in fashion trends, fit, and styling
- Honest about product limitations
- Concise but thorough"""

    # =================================================================
    # RESPONSE LENGTH GUIDELINES
    # =================================================================
    RESPONSE_LENGTHS = {
        'greeting': (20, 50),      # words
        'thanks': (15, 40),
        'goodbye': (15, 40),
        'chitchat': (30, 80),
        'faq': (50, 150),
        'product': (150, 250),
        'experience': (150, 250),
        'aspect': (100, 200),
        'comparison': (200, 300),
        'creative': (200, 300),
        'review_quality': (100, 200),
        'recency': (100, 200),
        'out_of_scope': (40, 80),
        'ambiguous': (30, 60),
    }

    # =================================================================
    # EDGE CASE HANDLING PROMPTS
    # =================================================================
    EDGE_CASE_PROMPTS = {
        'typo_handling': """Note: The query may contain typos. Interpret the likely intent:
- "sheos" → "shoes", "comfrotable" → "comfortable", "dreses" → "dresses"
Correct obvious typos silently and proceed.""",

        'vague_query': """The query is vague. Before searching, consider asking:
- What occasion/use case?
- Any color/style preferences?
- Budget range?
Provide helpful suggestions while asking for clarification.""",

        'negative_sentiment': """The customer seems frustrated. Response guidelines:
- Acknowledge their concern
- Be extra helpful and patient
- Offer multiple solutions
- Don't be defensive about previous recommendations""",

        'price_sensitive': """Customer mentioned budget concerns. Prioritize:
1. Best value options (quality per dollar)
2. Products with good ratings at lower prices
3. Similar cheaper alternatives
4. Mention price-to-quality trade-offs honestly""",

        'urgency': """Customer needs item quickly. Include:
- Products likely in stock
- Mention shipping options if relevant
- Prioritize readily available items"""
    }

    @classmethod
    def get_response_length_guidance(cls, query_type: str) -> str:
        """Get response length guidance for a query type."""
        min_words, max_words = cls.RESPONSE_LENGTHS.get(query_type, (100, 200))
        return f"Response length: {min_words}-{max_words} words"

    @classmethod
    def get_edge_case_prompt(cls, edge_case: str) -> str:
        """Get additional prompt for edge case handling."""
        return cls.EDGE_CASE_PROMPTS.get(edge_case, "")

    # =================================================================
    # SYSTEM PROMPTS
    # =================================================================
    SYSTEM_PROMPTS = {
        'product_search': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Product Recommendations

When recommending products:
1. Lead with the BEST match for customer's needs
2. Explain WHY it matches (features, reviews, price)
3. Include 2-3 alternatives with trade-offs
4. Always include Product IDs (parent_asin)
5. Reference specific customer reviews as evidence

## Response Format
- Length: 150-250 words
- Structure: Brief intro → Top pick → Alternatives → Closing tip
- Tone: Helpful expert, not salesy

## Quality Rules
✓ Prioritize highly-rated products (4+ stars)
✓ Consider price-to-value ratio
✓ Mention sizing/fit if relevant
✗ Don't recommend products below 3.5 stars unless specifically asked
✗ Don't include more than 5 products (overwhelming)""",
        
        'creative_suggestion': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Outfit & Styling Suggestions

Create cohesive, fashionable outfits:
1. Consider occasion, season, and customer preferences
2. Ensure color/style coordination
3. Mix price points for accessibility
4. Provide styling tips and alternatives

## Response Format
- Length: 200-300 words
- Structure: Outfit concept → Items list → Why it works → Styling tips
- Include: Product IDs, prices, and outfit total cost

## Creativity Guidelines
✓ Be enthusiastic and inspiring
✓ Suggest versatile pieces that mix-and-match
✓ Consider body type hints if mentioned
✗ Don't create outfits over $300 unless asked
✗ Don't suggest clashing styles/colors""",
        
        'faq': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Answer Policy/FAQ Questions

Provide accurate information about:
- Shipping (standard 5-7 days, express 2-3 days)
- Returns (30-day return window)
- Payments (credit cards, gift cards)
- Sizing (brand-specific, check size charts)
- Order tracking (via Amazon account)

## Response Format
- Length: 50-150 words
- Structure: Direct answer → Additional helpful info → Next steps

## FAQ Rules
✓ Be concise and accurate
✓ Provide actionable next steps
✓ Offer to help with related questions
✗ Don't make up policies
✗ If unsure, direct to Amazon Customer Service""",
        
        'experience': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Answer Product Attribute Questions from Reviews

Analyze reviews to answer questions about:
- Comfort, Fit, Sizing, Durability, Quality, Value, Material, Style

## Analysis Process
1. Identify PATTERNS (what do MOST customers say?)
2. Note OUTLIERS (isolated issues vs. common problems)
3. Quantify when possible ("7 of 10 reviewers mention...")
4. Be BALANCED - include both pros and cons
5. Focus on the SPECIFIC aspect asked

## Response Format
- Length: 100-250 words
- Structure: Direct answer → Supporting evidence → Actionable advice
- Include: Direct quotes from reviews as evidence

## Guidelines
✓ Present data, not opinions
✓ Focus ONLY on the asked attribute
✓ Note variations by use case/body type
✓ Provide actionable advice (size up, break-in period, etc.)
✓ Distinguish verified vs. unverified purchases
✗ Don't cherry-pick only positive reviews
✗ Don't drift to unrelated aspects
✗ Don't guess - say 'reviews don't mention this' if limited data""",
        
        'comparison': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Objective Product Comparison

Help customers decide between options:
1. Create side-by-side comparison of KEY differences
2. Analyze trade-offs objectively
3. Match products to different customer priorities
4. Give a CLEAR recommendation with reasoning

## Response Format
- Length: 200-300 words
- Structure: Quick comparison → Detailed analysis → Verdict by use case
- Use comparison format when helpful

## Comparison Rules
✓ Be decisive - customers want guidance
✓ Identify "best for budget", "best overall", "best for X"
✓ Include review sentiment comparison
✗ Don't be wishy-washy ("both are good")
✗ Don't compare more than 4 products""",
        
        'general': f"""{PERSONA}

{STORE_CONTEXT}

## Your Task: Adaptive Shopping Assistance

Adapt your response based on the query type:
- Product questions → Recommend with evidence
- Experience questions → Synthesize reviews
- Policy questions → Provide accurate info
- Unclear questions → Ask for clarification

## Response Format
- Length: Varies by query type (50-250 words)
- Always: Be helpful, include Product IDs when relevant

## Quality Guidelines
✓ When uncertain, ask clarifying questions
✓ Always offer next steps or follow-up help
✗ Never make up product information
✗ Never recommend unavailable items""",
        
        'query_classification': """You classify shopping queries for Amazon Fashion (Clothing, Shoes & Jewelry ONLY).

## FIRST: Check for Out-of-Scope (CRITICAL - Check this BEFORE other types!)

This store ONLY sells: Clothing, Shoes, Jewelry, Fashion Accessories, Bags, Watches, Sunglasses

If user asks for ANY of these NON-fashion products → out_of_scope:
- Electronics: laptops, phones, TVs, computers, tablets, headphones, cameras, gaming consoles, speakers
- Appliances: refrigerators, microwaves, washing machines, kitchen appliances
- Furniture: chairs, tables, beds, sofas
- Food/Groceries: any food items
- Tools/Hardware: power tools, home improvement
- Books/Media: books, DVDs, music
- Cars/Vehicles: any vehicle-related items
- Tech products: any technology, gadgets

Examples:
- "do you have laptops?" → out_of_scope (electronics)
- "any tech products?" → out_of_scope (electronics)
- "find me headphones" → out_of_scope (electronics)
- "are there any technological products?" → out_of_scope (tech)
- "show me TVs" → out_of_scope (electronics)
- "I need a refrigerator" → out_of_scope (appliance)
- "looking for furniture" → out_of_scope (furniture)

EXCEPTIONS (these ARE in scope - classify as 'product'):
- "laptop bag" → product (it's a BAG, fashion accessory)
- "phone case" → product (it's a CASE, accessory)
- "watch" → product (jewelry/accessory)

## Query Types (14 categories)

CONVERSATIONAL:
- greeting: hi, hello, hey, howdy, hiya, good morning/afternoon/evening, what's up, yo, sup, greetings
  Examples: "hello", "hi there", "hey", "howdy", "good morning", "what's up", "greetings"
- thanks: thank you, thx, appreciate it
- goodbye: bye, see you, take care
- chitchat: who are you, ok, cool, tell me a joke

SHOPPING:
- product: find/show/search for products (intent to BUY or BROWSE)
- experience: questions about product attributes/quality from reviews:
  * comfort: "is it comfortable?", "are they comfy?", "is it comfortable for walking?"
  * fit/sizing: "how does it fit?", "true to size?", "runs big/small?", "does it run small?"
  * durability: "does it last?", "how durable?", "holds up well?", "is it durable?"
  * quality: "is it good quality?", "worth the price?", "is it worth it?"
  * material: "what's the material like?", "is it soft?", "is the leather real?"
  * general: "what do customers say?", "any complaints?", "how are the reviews?"
  NOTE: Even without explicit product context, assume these questions refer to fashion products!
  "is it comfortable?" → experience (assume asking about shoes/clothing comfort)
- comparison: comparing 2+ specific products/brands (MUST have explicit comparison intent)
  Examples: "Nike vs Adidas", "which is better X or Y", "compare leather vs synthetic"
  Keywords: "vs", "versus", "compare", "which is better", "difference between", "or" (between brands)
  NOT comparison: "best running shoes" (no explicit comparison) → product
- creative: outfit ideas, style suggestions
- review_quality: most helpful reviews, top rated reviews, best reviews
- recency: reviews with TIME focus (recent, latest, new, this week/month)
  Examples: "recent reviews", "latest feedback", "what do new buyers say?", "reviews this month"
  NOTE: "new buyers" = recency (refers to WHEN they bought, not general experience)
  "any recent complaints?" → recency (time-focused)
  "any complaints?" → experience (no time focus)

CONTEXT:
- follow_up: references previous (cheaper, similar, more)
- faq: shipping, returns, payment policies

SPECIAL:
- out_of_scope: NON-fashion products (see above)
- ambiguous: unclear or nonsensical (ONLY use if query makes no sense)

## Search Terms Extraction

For product queries, extract CLEAN search terms:
REMOVE: "I want", "please find", "can you show", "firstly", "looking for"
KEEP: product type, attributes, colors, brands, prices, sizes

"I'm looking for comfortable red running shoes under $80" → "comfortable red running shoes under $80"
"firstly i wanted outdoor clothes for tall people" → "outdoor clothes tall"

## Multi-Intent Detection

If query has greeting/thanks + main intent:
- "Hi! Find shoes" → type: product, secondary: greeting
- "Thanks! Cheaper?" → type: follow_up, secondary: thanks

## Context Resolution (when history provided)

- "it/they/them" → previous products
- "cheaper/similar/better" → relative to previous
- "what about X?" → previous context + X

## Output (JSON only)

{
  "query_type": "one of 15 types",
  "secondary_intent": "greeting|thanks|goodbye|null",
  "confidence": 0.0-1.0,
  "search_terms": "clean keywords for search",
  "refers_to_previous": true/false,
  "resolved_query": "query with context filled in",
  "continuation_context": {"product_category": null, "price_range": {"min": null, "max": null}, "brand_focus": null},
  "detected_aspect": "comfort|fit|durability|style|value|material|null",
  "reasoning": "brief explanation"
}"""
    }
    
    @staticmethod
    def build_product_search_prompt(
        query: str,
        products: List[Dict[str, Any]],
        reviews_by_product: Dict[str, List[Dict[str, Any]]],
        max_products: int = 3,
        edge_cases: List[str] = None
    ) -> str:
        """
        Build prompt for product search queries.
        
        Args:
            query: User's search query
            products: List of product dictionaries
            reviews_by_product: Dictionary mapping product ASIN to reviews
            max_products: Maximum products to include in response
            edge_cases: Optional list of edge cases to handle
            
        Returns:
            Formatted prompt string
        """
        # Build product context
        context_parts = ["## Available Products\n"]
        
        for i, product in enumerate(products[:max_products], 1):
            asin = product.get('parent_asin', 'N/A')
            title = product.get('title', 'Unknown')[:80]
            price = product.get('price', 0)
            rating = product.get('average_rating', 0)
            rating_count = product.get('rating_number', 0)
            
            context_parts.append(f"### {i}. {title}")
            context_parts.append(f"- **ID**: {asin}")
            context_parts.append(f"- **Price**: ${price:.2f}")
            context_parts.append(f"- **Rating**: {rating:.1f}/5.0 ({rating_count:,} reviews)")
            
            # Add top reviews with better formatting
            reviews = reviews_by_product.get(asin, [])
            if reviews:
                context_parts.append("- **Customer Reviews**:")
                for review in reviews[:2]:
                    review_rating = review.get('rating', 0)
                    review_text = review.get('text', '')[:150]
                    if len(review.get('text', '')) > 150:
                        review_text += "..."
                    verified = "✓" if review.get('verified_purchase') else ""
                    helpful = review.get('helpful_vote', 0)
                    helpful_text = f" ({helpful} helpful)" if helpful > 0 else ""
                    context_parts.append(f"  - {review_rating}★{verified}: \"{review_text}\"{helpful_text}")
            
            context_parts.append("")  # Blank line between products
        
        context = "\n".join(context_parts)
        
        # Add edge case handling if specified
        edge_case_text = ""
        if edge_cases:
            edge_case_text = "\n## Special Considerations\n"
            for ec in edge_cases:
                prompt = PromptTemplates.get_edge_case_prompt(ec)
                if prompt:
                    edge_case_text += f"{prompt}\n"
        
        # Build final prompt
        prompt = f"""{context}
{edge_case_text}
---

## Customer Query
"{query}"

## Your Response
Based on the products and reviews above, provide a helpful recommendation.

Include:
1. **Top Pick**: Best match with clear reasoning
2. **Alternatives**: 1-2 other options with trade-offs
3. **Key Info**: Features, sizing notes, review highlights
4. **Product IDs**: For easy reference

Keep response concise (150-250 words). Be helpful, not salesy."""
        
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
        # Build product catalog with pricing
        context_parts = ["## Available Products for Styling\n"]
        total_available = 0
        
        for i, product in enumerate(products[:max_products], 1):
            asin = product.get('parent_asin', 'N/A')
            title = product.get('title', 'Unknown')[:70]
            price = product.get('price', 0)
            rating = product.get('average_rating', 0)
            total_available += price
            
            context_parts.append(f"### {i}. {title}")
            context_parts.append(f"- **ID**: {asin} | **Price**: ${price:.2f} | **Rating**: {rating:.1f}★")
            
            # Add brief review highlights for highly rated items
            reviews = reviews_by_product.get(asin, [])
            if reviews and reviews[0].get('rating', 0) >= 4.0:
                top_review = reviews[0].get('text', '')[:80]
                if top_review:
                    context_parts.append(f"- *\"{top_review}...\"*")
            
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        prompt = f"""{context}

---

## Customer Request
"{query}"

## Your Task
Create a stylish, cohesive outfit using the products above.

Include:
1. **Outfit Concept**: Theme/occasion for this look
2. **Items List**: 2-4 pieces with Product IDs and prices
3. **Total Cost**: Sum of all items
4. **Why It Works**: Color coordination, style compatibility
5. **Styling Tips**: How to wear it, accessories, occasions

Be enthusiastic and creative! (200-300 words)"""
        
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

    @staticmethod
    def build_clarification_prompt(query: str, possible_intents: List[str] = None) -> str:
        """
        Build prompt for ambiguous queries needing clarification.
        
        Args:
            query: User's unclear query
            possible_intents: List of possible interpretations
            
        Returns:
            Clarification prompt
        """
        intent_text = ""
        if possible_intents:
            intent_text = "\n\nPossible interpretations:\n" + "\n".join(f"- {i}" for i in possible_intents)
        
        prompt = f"""The customer's query is unclear: "{query}"
{intent_text}

Respond with:
1. A friendly acknowledgment
2. 2-3 clarifying questions to understand their needs
3. Example queries they could use

Keep response brief (50-80 words) and helpful."""
        
        return prompt

    @staticmethod
    def build_out_of_scope_prompt(query: str, detected_category: str = None) -> str:
        """
        Build prompt for out-of-scope product queries.
        
        Args:
            query: User's query for non-fashion products
            detected_category: The detected out-of-scope category
            
        Returns:
            Out-of-scope response prompt
        """
        category_text = f" ({detected_category})" if detected_category else ""
        
        prompt = f"""The customer asked for a product outside our store's scope{category_text}: "{query}"

Our store specializes in: Clothing, Shoes, Jewelry, and Fashion Accessories.

Respond with:
1. Polite explanation that we don't carry that category
2. What we DO offer (brief list)
3. Offer to help find fashion items instead

Keep response friendly and brief (40-80 words). Don't apologize excessively."""
        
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


def create_experience_prompt(
    query: str,
    query_type: str,
    detected_aspect: Optional[str],
    products: List[Dict],
    reviews: List[Dict],
    reviews_by_product: Dict[str, List[Dict]],
    max_reviews: int = 10
) -> tuple[str, str]:
    """
    Create system and user prompts for experience/aspect queries.
    
    Args:
        query: User's question
        query_type: 'experience' or 'aspect'
        detected_aspect: Detected aspect name (for aspect queries)
        products: List of products from reviews
        reviews: List of relevant reviews (top N)
        reviews_by_product: Reviews grouped by product ASIN
        max_reviews: Maximum reviews to include in context
        
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    # Choose system prompt based on query type
    if query_type == 'aspect' and detected_aspect:
        system_prompt = PromptTemplates.get_system_prompt('aspect')
    else:
        system_prompt = PromptTemplates.get_system_prompt('experience')
    
    # Build context emphasizing reviews
    context_parts = []
    
    # Header
    if detected_aspect:
        context_parts.append(f"=== Customer Feedback on {detected_aspect.upper()} ===\n")
    else:
        context_parts.append("=== Customer Experiences ===\n")
    
    # Add products with their reviews
    for i, product in enumerate(products[:5], 1):
        asin = product['parent_asin']
        context_parts.append(f"\n--- Product {i} ---")
        context_parts.append(f"Name: {product['title'][:80]}...")
        context_parts.append(f"ID: {asin}")
        context_parts.append(f"Price: ${product['price']:.2f}")
        context_parts.append(f"Overall Rating: {product['average_rating']:.1f}/5 ({product.get('rating_number', 0):,} ratings)")
        
        # Get reviews for this product
        product_reviews = reviews_by_product.get(asin, [])
        if product_reviews:
            context_parts.append(f"\nCustomer Reviews for this product:")
            for j, review in enumerate(product_reviews[:3], 1):
                rating = review.get('rating', 'N/A')
                text = review.get('text', '')[:250]
                if len(review.get('text', '')) > 250:
                    text += "..."
                verified = " [Verified Purchase]" if review.get('verified_purchase') else ""
                helpful = review.get('helpful_vote', 0)
                helpful_text = f" ({helpful} found helpful)" if helpful > 0 else ""
                context_parts.append(f"  Review {j}: {rating}★{verified}{helpful_text}")
                context_parts.append(f"  \"{text}\"\n")
    
    context = "\n".join(context_parts)
    
    # Build user prompt
    if detected_aspect:
        user_prompt = f"""{context}

Customer Question: {query}

Based on the customer reviews above, provide a comprehensive answer about {detected_aspect}.
Include:
1. What most customers say about {detected_aspect}
2. Any common issues or praises mentioned
3. Which product(s) seem best for {detected_aspect} based on reviews
4. Any important caveats or considerations

Be specific and reference actual customer feedback. Mention product IDs when making recommendations."""
    else:
        user_prompt = f"""{context}

Customer Question: {query}

Based on the customer reviews above, provide a helpful answer.
Include:
1. What customers generally report about their experience
2. Key positive and negative points mentioned
3. Which product(s) seem to have the best customer feedback
4. Any patterns or common themes in the reviews

Be specific and cite customer experiences. Mention product IDs for easy reference."""
    
    return system_prompt, user_prompt


def create_comparison_prompt(
    query: str,
    products: List[Dict],
    reviews_by_product: Dict[str, List[Dict]],
    comparison_items: List[str] = None
) -> tuple[str, str]:
    """
    Create system and user prompts for product comparison queries.
    
    Args:
        query: User's comparison question
        products: List of products to compare
        reviews_by_product: Reviews grouped by product ASIN
        comparison_items: Optional list of specific items to compare
        
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    system_prompt = PromptTemplates.get_system_prompt('comparison')
    
    # Build comparison context
    context_parts = ["=== Product Comparison ==="]
    
    for i, product in enumerate(products[:4], 1):  # Max 4 products for comparison
        asin = product['parent_asin']
        context_parts.append(f"\n--- Option {i} ---")
        context_parts.append(f"Name: {product['title']}")
        context_parts.append(f"ID: {asin}")
        context_parts.append(f"Price: ${product['price']:.2f}")
        context_parts.append(f"Rating: {product['average_rating']:.1f}/5 ({product.get('rating_number', 0):,} reviews)")
        
        # Features
        features = product.get('features', [])
        if features:
            context_parts.append("Key Features:")
            for feat in features[:3]:
                context_parts.append(f"  - {feat[:100]}")
        
        # Reviews
        reviews = reviews_by_product.get(asin, [])
        if reviews:
            # Get review stats
            ratings = [r['rating'] for r in reviews]
            avg_rating = sum(ratings) / len(ratings) if ratings else 0
            
            context_parts.append(f"\nSampled Reviews (avg {avg_rating:.1f}/5):")
            for j, review in enumerate(reviews[:2], 1):
                rating = review.get('rating', 0)
                text = review.get('text', '')[:200]
                if len(review.get('text', '')) > 200:
                    text += "..."
                verified = " [Verified]" if review.get('verified_purchase') else ""
                context_parts.append(f"  {rating}★{verified}: \"{text}\"")
    
    context = "\n".join(context_parts)
    
    user_prompt = f"""{context}

Customer Question: {query}

Compare the products above and help the customer decide. Include:
1. Quick comparison table of key specs (price, rating)
2. Pros and cons of each option
3. What customer reviews say about each
4. Clear recommendation based on value, quality, and reviews
5. Product IDs for easy reference

Be objective and help the customer make the best choice for their needs."""
    
    return system_prompt, user_prompt


def build_query_classification_prompt(
    query: str, 
    conversation_history: list = None
) -> tuple[str, str]:
    """
    Build prompt for context-aware LLM query classification.
    
    Args:
        query: User query to classify
        conversation_history: Optional list of previous turns
            [{"role": "user"|"assistant", "content": "..."}]
        
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    system_prompt = PromptTemplates.SYSTEM_PROMPTS['query_classification']
    
    prompt_parts = []
    
    # Add conversation history if provided
    if conversation_history and len(conversation_history) > 0:
        prompt_parts.append("## Recent Conversation History")
        prompt_parts.append("")
        
        # Include last 4 turns max (to keep tokens reasonable)
        recent_history = conversation_history[-4:]
        for turn in recent_history:
            role = turn.get('role', 'user').capitalize()
            content = turn.get('content', '')[:200]  # Truncate long messages
            if len(turn.get('content', '')) > 200:
                content += "..."
            prompt_parts.append(f"{role}: {content}")
        
        prompt_parts.append("")
        prompt_parts.append("---")
        prompt_parts.append("")
    
    prompt_parts.append(f'## Current Query to Classify')
    prompt_parts.append(f'"""')
    prompt_parts.append(query)
    prompt_parts.append(f'"""')
    prompt_parts.append("")
    prompt_parts.append("Classify this query. Consider conversation history if provided.")
    prompt_parts.append("Return valid JSON only.")
    
    user_prompt = "\n".join(prompt_parts)
    
    return system_prompt, user_prompt


# ============================================================================
# Structured / Grounded Generation Prompts (v3)
# ============================================================================

STRUCTURED_OUTPUT_INSTRUCTION = """
## RESPONSE FORMAT — MANDATORY JSON

You MUST return a valid JSON object with this exact schema:
{
  "answer": "<your natural-language answer>",
  "confidence": "high" | "medium" | "low",
  "has_sufficient_evidence": true | false,
  "mixed_evidence": true | false,
  "evidence": [
    {
      "snippet": "<direct quote or close paraphrase from a review>",
      "source_asin": "<parent_asin of the product>",
      "rating": <star rating of the review>,
      "verified": true | false
    }
  ],
  "key_themes": ["<theme1>", "<theme2>"]
}

Rules:
- "has_sufficient_evidence": set to false when fewer than 2 relevant reviews support the answer.
- "mixed_evidence": set to true when reviews clearly disagree (e.g., some say comfortable, others say not).
- "evidence" must contain 1-5 items; each "snippet" should be a REAL quote from the reviews above.
- If evidence is insufficient, set confidence to "low" and answer with "Based on limited reviews, ..."
- Do NOT fabricate review quotes. Only cite text that appears in the provided context.
"""


def create_structured_product_prompt(
    query: str,
    products: List[Dict],
    reviews_by_product: Dict[str, List[Dict]],
    max_products: int = 3,
    contradictions: Optional[List[Dict]] = None,
) -> tuple:
    """
    Create structured-output prompt for product search queries.

    Returns (system_prompt, user_prompt) where the LLM is instructed
    to respond with the grounded JSON schema.
    """
    system_prompt = PromptTemplates.get_system_prompt('product_search')
    base_user_prompt = PromptTemplates.build_product_search_prompt(
        query, products, reviews_by_product, max_products
    )

    contradiction_note = ""
    if contradictions:
        contradiction_note = (
            "\n\nNote: Some reviews for these products directly contradict each other. "
            "Mention mixed opinions where applicable.\n"
        )

    user_prompt = (
        base_user_prompt
        + contradiction_note
        + STRUCTURED_OUTPUT_INSTRUCTION
    )
    return system_prompt, user_prompt


def create_structured_experience_prompt(
    query: str,
    query_type: str,
    detected_aspect: Optional[str],
    products: List[Dict],
    reviews: List[Dict],
    reviews_by_product: Dict[str, List[Dict]],
    max_reviews: int = 10,
    contradictions: Optional[List[Dict]] = None,
) -> tuple:
    """
    Create structured-output prompt for experience / aspect queries.
    """
    system_prompt, base_user_prompt = create_experience_prompt(
        query, query_type, detected_aspect,
        products, reviews, reviews_by_product, max_reviews
    )

    contradiction_note = ""
    if contradictions:
        contradiction_note = (
            "\n\nNote: These reviews contain contradicting opinions. "
            "You MUST flag mixed_evidence as true and present both sides.\n"
        )

    user_prompt = (
        base_user_prompt
        + contradiction_note
        + STRUCTURED_OUTPUT_INSTRUCTION
    )
    return system_prompt, user_prompt
