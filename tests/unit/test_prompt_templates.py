"""
Test script for prompt templates.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.llm.prompt_templates import (
    PromptTemplates,
    create_product_search_prompt,
    create_creative_prompt,
    create_faq_prompt
)


def test_product_search_template():
    """Test product search prompt template."""
    print("=" * 70)
    print("Test 1: Product Search Template")
    print("=" * 70)
    
    # Sample data
    products = [
        {
            'title': 'Blue Cotton Summer Dress',
            'parent_asin': 'B001ABC123',
            'price': 45.99,
            'average_rating': 4.5,
            'rating_number': 234
        },
        {
            'title': 'Floral Maxi Dress for Women',
            'parent_asin': 'B002DEF456',
            'price': 52.99,
            'average_rating': 4.7,
            'rating_number': 567
        }
    ]
    
    reviews = {
        'B001ABC123': [
            {'rating': 5, 'text': 'Perfect dress for summer! Very comfortable and the blue color is beautiful. Fits true to size.'},
            {'rating': 4, 'text': 'Nice quality fabric. A bit long for my height but overall happy with the purchase.'}
        ],
        'B002DEF456': [
            {'rating': 5, 'text': 'Absolutely love this dress! The floral pattern is gorgeous and it is very flattering.'}
        ]
    }
    
    query = "I'm looking for a blue dress for a summer wedding under $50"
    
    system_prompt, user_prompt = create_product_search_prompt(query, products, reviews)
    
    print(f"\nQuery: {query}\n")
    print(f"System Prompt:\n{system_prompt}\n")
    print(f"User Prompt:\n{user_prompt}\n")
    print(f"Estimated tokens: ~{len(user_prompt) // 4}")
    print("\n✓ Template generated successfully!")


def test_creative_template():
    """Test creative suggestion prompt template."""
    print("\n" + "=" * 70)
    print("Test 2: Creative Suggestion Template")
    print("=" * 70)
    
    products = [
        {
            'title': 'White Linen Shirt - Men',
            'parent_asin': 'B003GHI789',
            'price': 34.99,
            'average_rating': 4.6,
            'rating_number': 123
        },
        {
            'title': 'Navy Blue Chinos',
            'parent_asin': 'B004JKL012',
            'price': 42.99,
            'average_rating': 4.4,
            'rating_number': 98
        },
        {
            'title': 'Brown Leather Belt',
            'parent_asin': 'B005MNO345',
            'price': 24.99,
            'average_rating': 4.8,
            'rating_number': 456
        }
    ]
    
    reviews = {
        'B003GHI789': [{'rating': 5, 'text': 'Excellent quality linen. Perfect for summer.'}],
        'B004JKL012': [{'rating': 4, 'text': 'Great fit and comfortable fabric.'}],
        'B005MNO345': [{'rating': 5, 'text': 'High quality leather belt. Very durable.'}]
    }
    
    query = "Create a smart casual look for a man for a summer date night"
    
    system_prompt, user_prompt = create_creative_prompt(query, products, reviews)
    
    print(f"\nQuery: {query}\n")
    print(f"System Prompt:\n{system_prompt}\n")
    print(f"User Prompt:\n{user_prompt}\n")
    print(f"Estimated tokens: ~{len(user_prompt) // 4}")
    print("\n✓ Template generated successfully!")


def test_faq_template():
    """Test FAQ prompt template."""
    print("\n" + "=" * 70)
    print("Test 3: FAQ Template")
    print("=" * 70)
    
    faq_context = """
Q: What is your return policy?
A: We accept returns within 30 days of purchase. Items must be unused and in original packaging.

Q: How long does shipping take?
A: Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available for an additional fee.

Q: Do you offer free shipping?
A: Yes, we offer free shipping on orders over $25.
"""
    
    query = "Can I return a dress I bought 2 weeks ago if I don't like it?"
    
    system_prompt, user_prompt = create_faq_prompt(query, faq_context)
    
    print(f"\nQuery: {query}\n")
    print(f"System Prompt:\n{system_prompt}\n")
    print(f"User Prompt:\n{user_prompt}\n")
    print(f"Estimated tokens: ~{len(user_prompt) // 4}")
    print("\n✓ Template generated successfully!")


def test_compact_template():
    """Test compact product template."""
    print("\n" + "=" * 70)
    print("Test 4: Compact Product Template")
    print("=" * 70)
    
    products = [
        {
            'title': 'Blue Cotton Summer Dress with Floral Pattern and Adjustable Straps',
            'parent_asin': 'B001ABC123',
            'price': 45.99,
            'average_rating': 4.5,
            'rating_number': 234
        },
        {
            'title': 'Elegant Floral Maxi Dress for Women - Perfect for Special Occasions',
            'parent_asin': 'B002DEF456',
            'price': 52.99,
            'average_rating': 4.7,
            'rating_number': 567
        }
    ]
    
    query = "blue dress under $50"
    
    compact_prompt = PromptTemplates.build_compact_product_prompt(query, products)
    
    print(f"\nQuery: {query}\n")
    print(f"Compact Prompt:\n{compact_prompt}\n")
    print(f"Estimated tokens: ~{len(compact_prompt) // 4}")
    print("\n✓ Compact template generated successfully!")


def test_error_templates():
    """Test error and no results templates."""
    print("\n" + "=" * 70)
    print("Test 5: Error and No Results Templates")
    print("=" * 70)
    
    # Test error prompt
    query = "find purple unicorn dress"
    error_msg = "Database connection timeout"
    error_prompt = PromptTemplates.build_error_prompt(query, error_msg)
    
    print(f"\nError Prompt:\n{error_prompt}\n")
    
    # Test no results prompt
    no_results_prompt = PromptTemplates.build_no_results_prompt(query)
    
    print(f"No Results Prompt:\n{no_results_prompt}\n")
    print("\n✓ Error templates generated successfully!")


def test_system_prompts():
    """Test all system prompts."""
    print("\n" + "=" * 70)
    print("Test 6: System Prompts")
    print("=" * 70)
    
    prompt_types = ['product_search', 'creative_suggestion', 'faq', 'general']
    
    for ptype in prompt_types:
        system_prompt = PromptTemplates.get_system_prompt(ptype)
        print(f"\n{ptype.upper()}:")
        print(f"{system_prompt[:100]}...")
        print(f"Length: {len(system_prompt)} chars (~{len(system_prompt) // 4} tokens)")
    
    print("\n✓ All system prompts retrieved successfully!")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("TESTING PROMPT TEMPLATES")
    print("=" * 70 + "\n")
    
    try:
        test_product_search_template()
        test_creative_template()
        test_faq_template()
        test_compact_template()
        test_error_templates()
        test_system_prompts()
        
        print("\n" + "=" * 70)
        print("ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ Testing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
