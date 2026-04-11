#!/usr/bin/env python3
"""
Test script for expanded FAQ system.
Tests FAQ_KEYWORDS, FAQ_RESPONSES, and keyword matching.

Run: python -m pytest tests/unit/test_faq_system.py
  or: python tests/unit/test_faq_system.py
"""

import sys
import os
# Go up two levels: tests/unit -> tests -> project_root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from typing import Dict, List, Tuple

class TestResults:
    """Track test results."""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.tests: List[Tuple[str, bool, str]] = []
    
    def add(self, name: str, passed: bool, message: str = ""):
        self.tests.append((name, passed, message))
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_summary(self):
        print("\n" + "=" * 70)
        print("FAQ SYSTEM TEST RESULTS")
        print("=" * 70)
        
        for name, passed, message in self.tests:
            status = "✓" if passed else "✗"
            print(f"  {status} {name}")
            if message and not passed:
                print(f"      {message}")
        
        print("-" * 70)
        total = self.passed + self.failed
        print(f"Total: {self.passed}/{total} passed ({100*self.passed/total:.1f}%)")
        print("=" * 70)


def test_faq_keywords_structure():
    """Test FAQ_KEYWORDS structure and content."""
    from src.rag.constants import FAQ_KEYWORDS
    
    results = TestResults()
    
    # Test 1: FAQ_KEYWORDS is a dictionary
    results.add(
        "FAQ_KEYWORDS is dict",
        isinstance(FAQ_KEYWORDS, dict),
        f"Got {type(FAQ_KEYWORDS)}"
    )
    
    # Test 2: Has required base categories
    required_categories = ['how', 'what', 'when', 'where', 'why', 'policy', 'help', 'general']
    for cat in required_categories:
        results.add(
            f"Has category '{cat}'",
            cat in FAQ_KEYWORDS,
            f"Missing category: {cat}"
        )
    
    # Test 3: Has expanded categories
    expanded_categories = ['order', 'shipping', 'payment', 'account', 'size', 'care', 'return', 'gift', 'security']
    for cat in expanded_categories:
        results.add(
            f"Has expanded category '{cat}'",
            cat in FAQ_KEYWORDS,
            f"Missing expanded category: {cat}"
        )
    
    # Test 4: All categories have keyword lists
    for cat, keywords in FAQ_KEYWORDS.items():
        results.add(
            f"Category '{cat}' has keywords",
            isinstance(keywords, list) and len(keywords) > 0,
            f"Category {cat} has invalid keywords: {keywords}"
        )
    
    # Test 5: Total keyword count is substantial
    total_keywords = sum(len(kw) for kw in FAQ_KEYWORDS.values())
    results.add(
        f"Has substantial keywords ({total_keywords}+)",
        total_keywords >= 50,
        f"Only {total_keywords} keywords total"
    )
    
    return results


def test_faq_responses_structure():
    """Test FAQ_RESPONSES structure and content."""
    from src.rag.constants import FAQ_RESPONSES
    
    results = TestResults()
    
    # Test 1: FAQ_RESPONSES is a dictionary
    results.add(
        "FAQ_RESPONSES is dict",
        isinstance(FAQ_RESPONSES, dict),
        f"Got {type(FAQ_RESPONSES)}"
    )
    
    # Test 2: Has original categories
    original_categories = ['return', 'shipping', 'track', 'payment', 'warranty', 'contact']
    for cat in original_categories:
        results.add(
            f"Has original category '{cat}'",
            cat in FAQ_RESPONSES,
            f"Missing original category: {cat}"
        )
    
    # Test 3: Has expanded categories
    expanded_categories = [
        'refund', 'exchange', 'international_shipping', 'delivery',
        'payment_problem', 'promo_code', 'gift_card', 'account', 'password',
        'delete_account', 'size_guide', 'care', 'authenticity',
        'cancel_order', 'order_status', 'missing_order', 'security', 'fraud',
        'gift', 'subscription', 'feedback', 'general'
    ]
    for cat in expanded_categories:
        results.add(
            f"Has expanded category '{cat}'",
            cat in FAQ_RESPONSES,
            f"Missing expanded category: {cat}"
        )
    
    # Test 4: All responses are non-empty strings
    for key, response in FAQ_RESPONSES.items():
        results.add(
            f"Response '{key}' is valid string",
            isinstance(response, str) and len(response) > 50,
            f"Response {key} is too short or invalid: {len(response) if isinstance(response, str) else type(response)}"
        )
    
    # Test 5: Responses contain helpful information (bullet points or markdown)
    formatted_responses = sum(1 for r in FAQ_RESPONSES.values() if '•' in r or '**' in r or '\n' in r)
    results.add(
        f"Most responses are formatted ({formatted_responses}/{len(FAQ_RESPONSES)})",
        formatted_responses >= len(FAQ_RESPONSES) * 0.8,
        f"Only {formatted_responses} formatted responses"
    )
    
    return results


def test_faq_keyword_matching():
    """Test FAQ keyword matching logic."""
    results = TestResults()
    
    # Define keyword mappings (same as in rag_system.py)
    from src.rag.constants import FAQ_RESPONSES
    
    faq_keyword_mappings = [
        # Order-related (specific first)
        (['cancel order', 'cancel my order', 'cancellation'], 'cancel_order'),
        (['order status', 'order update', 'order progress', 'status of my order', 'where is my order'], 'order_status'),
        (['missing order', 'lost order', 'never received', 'not delivered', 'where is my package', 'never arrived', 'didn\'t arrive'], 'missing_order'),
        (['track', 'tracking'], 'track'),
        
        # Returns & Refunds (specific first)
        (['exchange', 'swap', 'change size', 'different size'], 'exchange'),
        (['refund status', 'refund process', 'money back', 'when will i get my refund'], 'refund'),
        (['return', 'send back', 'return policy'], 'return'),
        
        # Shipping (specific first)
        (['international ship', 'ship internationally', 'overseas', 'ship abroad'], 'international_shipping'),
        (['delivery', 'when will it arrive', 'delivery date', 'arrive'], 'delivery'),
        (['ship', 'shipping', 'shipping cost', 'shipping time'], 'shipping'),
        
        # Payment (specific first)
        (['promo code', 'discount code', 'coupon', 'promo'], 'promo_code'),
        (['gift card', 'gift code', 'redeem gift', 'gift card balance'], 'gift_card'),
        (['payment failed', 'payment declined', 'card declined', 'payment problem', 'was declined'], 'payment_problem'),
        (['payment secure', 'is it secure', 'secure payment', 'safe to pay'], 'security'),
        (['payment', 'pay', 'credit card', 'debit card', 'paypal', 'payment method'], 'payment'),
        
        # Account (specific first)
        (['delete account', 'close account', 'deactivate account', 'delete my account', 'close my account'], 'delete_account'),
        (['password', 'forgot password', 'reset password', 'change password'], 'password'),
        (['account', 'my account', 'login', 'sign in', 'profile'], 'account'),
        
        # Product-related
        (['size guide', 'size chart', 'sizing', 'how to measure', 'what size'], 'size_guide'),
        (['care', 'clean', 'wash', 'maintenance', 'how to clean'], 'care'),
        (['authentic', 'genuine', 'real', 'fake', 'counterfeit'], 'authenticity'),
        (['warranty', 'guarantee', 'covered', 'warranty claim'], 'warranty'),
        
        # Gift & Special
        (['gift wrap', 'gift option', 'send as gift', 'gift receipt', 'gift message', 'as a gift'], 'gift'),
        (['subscription', 'subscribe', 'auto-delivery', 'recurring'], 'subscription'),
        
        # Security
        (['fraud', 'scam', 'suspicious', 'unauthorized', 'hacked', 'phishing'], 'fraud'),
        (['security', 'secure', 'privacy', 'safe', 'protect'], 'security'),
        
        # Support
        (['feedback', 'leave feedback', 'write review', 'leave a review'], 'feedback'),
        (['contact', 'support', 'customer service', 'speak to someone', 'call'], 'contact'),
    ]
    
    def match_query(query: str) -> str:
        query_lower = query.lower()
        for keywords, faq_key in faq_keyword_mappings:
            for keyword in keywords:
                if keyword in query_lower:
                    if faq_key in FAQ_RESPONSES:
                        return faq_key
                    break
        return 'general'
    
    # Test queries for each category
    test_cases = [
        # Returns
        ("What is your return policy?", "return"),
        ("Can I return this item?", "return"),
        ("I want to exchange this for a different size", "exchange"),
        ("When will I get my refund?", "refund"),
        
        # Shipping
        ("How much does shipping cost?", "shipping"),
        ("When will my order arrive?", "delivery"),
        ("Do you ship internationally?", "international_shipping"),
        ("How can I track my order?", "track"),
        
        # Payment
        ("What payment methods do you accept?", "payment"),
        ("My payment was declined", "payment_problem"),
        ("How do I use a promo code?", "promo_code"),
        ("I have a gift card", "gift_card"),
        
        # Account
        ("How do I create an account?", "account"),
        ("I forgot my password", "password"),
        ("How can I delete my account?", "delete_account"),
        
        # Product Info
        ("Where is the size guide?", "size_guide"),
        ("How do I clean these shoes?", "care"),
        ("Is this product authentic?", "authenticity"),
        ("What's the warranty on this?", "warranty"),
        
        # Orders
        ("I want to cancel my order", "cancel_order"),
        ("What's the status of my order?", "order_status"),
        ("My order never arrived", "missing_order"),
        
        # Security - updated to use correct keywords
        ("Is it secure to pay here?", "security"),
        ("I think I received a scam email", "fraud"),
        
        # Other
        ("How do I leave a review?", "feedback"),
        ("How can I contact customer service?", "contact"),
        ("Do you have a subscription service?", "subscription"),
        ("Can I send this as a gift?", "gift"),
    ]
    
    for query, expected_category in test_cases:
        matched = match_query(query)
        results.add(
            f"Query: '{query[:40]}...' → {expected_category}",
            matched == expected_category,
            f"Expected '{expected_category}', got '{matched}'"
        )
    
    return results


def test_faq_handler():
    """Test FAQHandler class."""
    results = TestResults()
    
    try:
        from src.rag.handlers.faq_handler import FAQHandler
        
        # Test 1: Can instantiate without LLM
        handler = FAQHandler(llm_client=None, use_llm=False)
        results.add("FAQHandler instantiates", True)
        
        # Test 2: Has faq_responses
        results.add(
            "FAQHandler has faq_responses",
            hasattr(handler, 'faq_responses') and isinstance(handler.faq_responses, dict),
            "Missing or invalid faq_responses"
        )
        
        # Test 3: Handle method exists
        results.add(
            "FAQHandler has handle method",
            hasattr(handler, 'handle') and callable(handler.handle),
            "Missing handle method"
        )
        
        # Test 4: Can handle basic query
        response = handler.handle("What is your return policy?")
        results.add(
            "Can handle return policy query",
            isinstance(response, dict) and 'response' in response,
            f"Invalid response: {response}"
        )
        
        # Test 5: Response contains return info
        results.add(
            "Response contains return info",
            'return' in response.get('response', '').lower() or '30 day' in response.get('response', '').lower(),
            f"Response doesn't mention returns: {response.get('response', '')[:100]}"
        )
        
        # Test 6: Can handle new categories
        new_queries = [
            ("How do I use a promo code?", "promo"),
            ("I think I was scammed", "fraud"),
            ("How do I close my account?", "account"),
        ]
        
        for query, expected_word in new_queries:
            resp = handler.handle(query)
            results.add(
                f"Handles new query: {query[:30]}...",
                isinstance(resp, dict) and 'response' in resp and len(resp['response']) > 50,
                f"Invalid response for {query}"
            )
        
    except Exception as e:
        results.add("FAQHandler tests", False, str(e))
    
    return results


def test_response_quality():
    """Test the quality and completeness of FAQ responses."""
    from src.rag.constants import FAQ_RESPONSES
    
    results = TestResults()
    
    # Test 1: All responses have actionable information
    for key, response in FAQ_RESPONSES.items():
        has_action = any(word in response.lower() for word in [
            'click', 'go to', 'visit', 'contact', 'call', 'email', 
            'select', 'enter', 'check', 'can', 'will', 'available',
            'processed', 'refund', 'track', 'help', 'i\'m here'
        ])
        results.add(
            f"Response '{key}' has actionable info",
            has_action,
            f"No actionable words found in {key}"
        )
    
    # Test 2: Policy responses include timeframes
    policy_responses = ['return', 'refund', 'shipping', 'delivery']
    for key in policy_responses:
        if key in FAQ_RESPONSES:
            has_time = any(word in FAQ_RESPONSES[key].lower() for word in [
                'day', 'hour', 'week', 'business', 'within', 'after'
            ])
            results.add(
                f"Response '{key}' includes timeframe",
                has_time,
                f"No timeframe found in {key}"
            )
    
    # Test 3: Contact response has multiple channels
    if 'contact' in FAQ_RESPONSES:
        contact = FAQ_RESPONSES['contact'].lower()
        channels = sum(1 for word in ['phone', 'email', 'chat', 'twitter', '888'] if word in contact)
        results.add(
            f"Contact has multiple channels ({channels})",
            channels >= 2,
            f"Only {channels} contact channels mentioned"
        )
    
    # Test 4: Security responses have warnings
    security_responses = ['security', 'fraud']
    for key in security_responses:
        if key in FAQ_RESPONSES:
            has_warning = any(word in FAQ_RESPONSES[key].lower() for word in [
                'never', 'don\'t', 'suspicious', 'protect', 'warning', '⚠️', '🚨'
            ])
            results.add(
                f"Response '{key}' has security warning",
                has_warning,
                f"No warning found in {key}"
            )
    
    return results


def run_all_tests():
    """Run all FAQ system tests."""
    print("\n" + "=" * 70)
    print("FAQ SYSTEM COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    
    all_results = TestResults()
    
    # Run test suites
    test_suites = [
        ("FAQ Keywords Structure", test_faq_keywords_structure),
        ("FAQ Responses Structure", test_faq_responses_structure),
        ("Keyword Matching Logic", test_faq_keyword_matching),
        ("FAQ Handler Class", test_faq_handler),
        ("Response Quality", test_response_quality),
    ]
    
    for suite_name, test_func in test_suites:
        print(f"\n--- {suite_name} ---")
        try:
            results = test_func()
            for test in results.tests:
                all_results.tests.append(test)
                if test[1]:
                    all_results.passed += 1
                else:
                    all_results.failed += 1
        except Exception as e:
            all_results.add(f"{suite_name} failed", False, str(e))
    
    all_results.print_summary()
    return all_results.failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
