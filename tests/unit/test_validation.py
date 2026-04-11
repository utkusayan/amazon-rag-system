"""
Unit Tests for Validation Module.

Tests all validation functions in src/utils/validation.py
for the graduation thesis requirements.

Author: Amazon RAG System Project
Date: December 2025

Run with: python tests/unit/test_validation.py
"""
import sys
import os

# Add project root to path (tests/unit -> tests -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.validation import (
    validate_query,
    sanitize_query,
    is_potentially_malicious,
    validate_price,
    validate_rating,
    validate_limit,
    validate_asin,
    validate_search_params,
    clean_text_for_display,
    extract_safe_number,
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
)


# ================================================================
# Test Results Tracking
# ================================================================
class TestResults:
    """
    Test results tracker for comprehensive reporting.
    
    Tracks total tests, passed/failed counts, and failure details
    for generating thesis-quality test reports.
    """
    
    def __init__(self):
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.failures = []
        self.test_details = []
    
    def add_result(self, test_name: str, passed: bool, details: str = ""):
        """Add a test result."""
        self.total += 1
        self.test_details.append({
            'name': test_name,
            'passed': passed,
            'details': details
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append((test_name, details))
    
    def print_summary(self):
        """Print comprehensive test summary."""
        print("\n" + "=" * 70)
        print("TEST SUMMARY - VALIDATION MODULE")
        print("=" * 70)
        print(f"Total Tests: {self.total}")
        print(f"Passed: {self.passed} ({self.passed/self.total*100:.1f}%)")
        print(f"Failed: {self.failed} ({self.failed/self.total*100:.1f}%)")
        
        if self.failures:
            print("\n[X] Failed Tests:")
            for name, details in self.failures:
                print(f"  - {name}")
                if details:
                    print(f"    {details}")
        else:
            print("\n[OK] All tests passed!")
        
        print("=" * 70)
        return self.failed == 0


results = TestResults()


def print_test_header(test_name: str):
    """Print formatted test header."""
    print("\n" + "=" * 70)
    print(f"TEST: {test_name}")
    print("=" * 70)


def print_result(description: str, passed: bool, details: str = ""):
    """Print test result with status indicator."""
    status = "[PASS]" if passed else "[FAIL]"
    print(f"  {status}: {description}")
    if details and not passed:
        print(f"         {details}")


# ================================================================
# Test: validate_query
# ================================================================
def test_validate_query():
    """
    Test query validation function.
    
    Tests:
    - Normal queries
    - Empty/None inputs
    - Security: XSS, JavaScript injection, template injection
    - Length limits
    - Whitespace handling
    """
    print_test_header("validate_query()")
    
    test_cases = [
        # (input, expected_valid, description)
        ("Find running shoes", True, "Normal query"),
        ("shoes", True, "Short valid query"),
        ("", False, "Empty string"),
        (None, False, "None input"),
        ("   ", False, "Only whitespace"),
        ("a", True, "Single character (minimum length)"),
        ("Find comfortable shoes under $50", True, "Query with price"),
        ("What are the best rated boots?", True, "Question query"),
        ("<script>alert('xss')</script>", False, "Script injection (XSS)"),
        ("Find shoes javascript:void(0)", False, "JavaScript protocol"),
        ("Normal query with {{template}}", False, "Template injection"),
        ("A" * 1500, True, "Long query (should truncate)"),
        ("Query with\nmultiple\nlines", True, "Multi-line query"),
        ("Query with   extra   spaces", True, "Extra whitespace"),
        ("Query with special chars: @#$%", True, "Special characters (allowed)"),
        ("Find red dress onclick=hack()", False, "Event handler injection"),
        ("${process.env.SECRET}", False, "Template literal injection"),
    ]
    
    for input_val, expected_valid, description in test_cases:
        sanitized, is_valid, error = validate_query(input_val)
        passed = is_valid == expected_valid
        
        details = ""
        if not passed:
            details = f"Expected valid={expected_valid}, got valid={is_valid}, error={error}"
        
        print_result(description, passed, details)
        results.add_result(f"validate_query: {description}", passed, details)
    
    # Test truncation for long queries
    long_query = "A" * 1500
    sanitized, is_valid, _ = validate_query(long_query)
    truncation_test = len(sanitized) <= MAX_QUERY_LENGTH
    print_result("Long query truncation", truncation_test, 
                 f"Length: {len(sanitized)} <= {MAX_QUERY_LENGTH}")
    results.add_result("validate_query: truncation", truncation_test)


# ================================================================
# Test: sanitize_query
# ================================================================
def test_sanitize_query():
    """
    Test quick query sanitization.
    
    Tests:
    - Whitespace trimming
    - Whitespace normalization
    - HTML escaping
    """
    print_test_header("sanitize_query()")
    
    test_cases = [
        ("  Hello World  ", "Hello World", "Trim whitespace"),
        ("Multiple   spaces   here", "Multiple spaces here", "Normalize spaces"),
        ("", "", "Empty string"),
        ("Normal query", "Normal query", "No changes needed"),
        ("<b>bold</b>", "&lt;b&gt;bold&lt;/b&gt;", "HTML escape"),
        ("Line1\nLine2", "Line1 Line2", "Newline normalization"),
    ]
    
    for input_val, expected, description in test_cases:
        result = sanitize_query(input_val)
        passed = result == expected
        details = f"Expected: '{expected}', Got: '{result}'" if not passed else ""
        
        print_result(description, passed, details)
        results.add_result(f"sanitize_query: {description}", passed, details)


# ================================================================
# Test: is_potentially_malicious
# ================================================================
def test_is_potentially_malicious():
    """
    Test malicious content detection.
    
    Tests:
    - Safe queries
    - Script tags
    - Event handlers
    - JavaScript protocol
    - Template injections
    """
    print_test_header("is_potentially_malicious()")
    
    test_cases = [
        ("Normal search query", False, "Normal query"),
        ("", False, "Empty string"),
        ("<script>alert(1)</script>", True, "Script tag"),
        ("onclick=hack()", True, "Event handler"),
        ("javascript:alert(1)", True, "JavaScript protocol"),
        ("{{malicious}}", True, "Template injection (Jinja/Django)"),
        ("${env.SECRET}", True, "Template literal (JS)"),
        ("Find shoes under $50", False, "Price with dollar sign (safe)"),
        ("<<<<>>>>{{{{", True, "Many suspicious chars"),
    ]
    
    for input_val, expected, description in test_cases:
        result = is_potentially_malicious(input_val)
        passed = result == expected
        details = f"Expected: {expected}, Got: {result}" if not passed else ""
        
        print_result(description, passed, details)
        results.add_result(f"is_potentially_malicious: {description}", passed, details)


# ================================================================
# Test: validate_price
# ================================================================
def test_validate_price():
    """
    Test price validation.
    
    Tests:
    - Valid float/int prices
    - String number conversion
    - None handling
    - Negative prices
    - Maximum price limit
    """
    print_test_header("validate_price()")
    
    test_cases = [
        # (input, allow_none, expected_valid, expected_value, description)
        (50.0, True, True, 50.0, "Valid float price"),
        (50, True, True, 50.0, "Valid integer price"),
        ("50.99", True, True, 50.99, "String number"),
        (None, True, True, None, "None with allow_none=True"),
        (None, False, False, None, "None with allow_none=False"),
        (-10, True, False, None, "Negative price"),
        (0, True, True, 0.0, "Zero price"),
        (999999, True, False, None, "Price exceeds max (100000)"),
        ("not a number", True, False, None, "Invalid string"),
        (99999, True, True, 99999.0, "Just under max"),
        (25.50, True, True, 25.50, "Decimal price"),
    ]
    
    for input_val, allow_none, expected_valid, expected_value, description in test_cases:
        value, is_valid, error = validate_price(input_val, allow_none=allow_none)
        
        valid_match = is_valid == expected_valid
        value_match = (value == expected_value) if expected_valid else True
        passed = valid_match and value_match
        
        details = ""
        if not passed:
            details = f"Expected valid={expected_valid}, value={expected_value}; Got valid={is_valid}, value={value}"
        
        print_result(description, passed, details)
        results.add_result(f"validate_price: {description}", passed, details)


# ================================================================
# Test: validate_rating
# ================================================================
def test_validate_rating():
    """
    Test rating validation.
    
    Tests:
    - Valid ratings (0-5)
    - Clamping behavior
    - None handling
    - String conversion
    """
    print_test_header("validate_rating()")
    
    test_cases = [
        # (input, expected_valid, expected_value, description)
        (4.5, True, 4.5, "Valid rating"),
        (0, True, 0.0, "Zero rating (minimum)"),
        (5, True, 5.0, "Maximum rating"),
        (-1, True, 0.0, "Negative rating (clamped to 0)"),
        (6, True, 5.0, "Over maximum (clamped to 5)"),
        (10, True, 5.0, "Way over maximum (clamped)"),
        (None, True, None, "None value"),
        ("4.5", True, 4.5, "String rating"),
        ("invalid", False, None, "Invalid string"),
        (3.7, True, 3.7, "Decimal rating"),
    ]
    
    for input_val, expected_valid, expected_value, description in test_cases:
        value, is_valid, error = validate_rating(input_val)
        
        valid_match = is_valid == expected_valid
        value_match = (value == expected_value) if is_valid else True
        passed = valid_match and value_match
        
        details = ""
        if not passed:
            details = f"Expected valid={expected_valid}, value={expected_value}; Got valid={is_valid}, value={value}"
        
        print_result(description, passed, details)
        results.add_result(f"validate_rating: {description}", passed, details)


# ================================================================
# Test: validate_limit
# ================================================================
def test_validate_limit():
    """
    Test limit validation.
    
    Tests:
    - Valid limits
    - Default value behavior
    - Clamping to min/max
    """
    print_test_header("validate_limit()")
    
    test_cases = [
        # (input, default, min_val, max_val, expected_value, description)
        (10, 10, 1, 100, 10, "Valid limit"),
        (None, 10, 1, 100, 10, "None uses default"),
        (0, 10, 1, 100, 1, "Below min (clamped to 1)"),
        (150, 10, 1, 100, 100, "Above max (clamped to 100)"),
        ("50", 10, 1, 100, 50, "String number"),
        (1, 10, 1, 100, 1, "At minimum"),
        (100, 10, 1, 100, 100, "At maximum"),
        (50, 25, 10, 100, 50, "Middle value"),
    ]
    
    for input_val, default, min_val, max_val, expected_value, description in test_cases:
        value, is_valid, error = validate_limit(input_val, default=default, min_val=min_val, max_val=max_val)
        
        value_match = value == expected_value
        passed = value_match
        
        details = ""
        if not passed:
            details = f"Expected value={expected_value}; Got value={value}"
        
        print_result(description, passed, details)
        results.add_result(f"validate_limit: {description}", passed, details)


# ================================================================
# Test: validate_asin
# ================================================================
def test_validate_asin():
    """
    Test ASIN validation.
    
    ASINs are Amazon Standard Identification Numbers:
    - 10 alphanumeric characters
    - Usually start with B0
    
    Tests:
    - Valid ASINs
    - Case handling
    - Length validation
    - Invalid characters
    """
    print_test_header("validate_asin()")
    
    test_cases = [
        # (input, expected_valid, description)
        ("B08N5WRWNW", True, "Valid ASIN"),
        ("b08n5wrwnw", True, "Lowercase ASIN (should uppercase)"),
        ("  B08N5WRWNW  ", True, "ASIN with whitespace"),
        ("B08N5WRW", False, "Too short (8 chars)"),
        ("B08N5WRWNWX", False, "Too long (11 chars)"),
        ("B08N5WRWN!", False, "Invalid character (!)"),
        ("", False, "Empty string"),
        ("1234567890", True, "All numeric (valid ASIN format)"),
        ("ABCDEFGHIJ", True, "All letters"),
        ("B0CX5R8QNM", True, "Typical product ASIN"),
    ]
    
    for input_val, expected_valid, description in test_cases:
        if input_val:
            asin, is_valid, error = validate_asin(input_val)
        else:
            asin, is_valid, error = ('', False, 'ASIN cannot be empty')
        
        passed = is_valid == expected_valid
        details = ""
        if not passed:
            details = f"Expected valid={expected_valid}; Got valid={is_valid}, error={error}"
        
        print_result(description, passed, details)
        results.add_result(f"validate_asin: {description}", passed, details)


# ================================================================
# Test: validate_search_params
# ================================================================
def test_validate_search_params():
    """
    Test batch parameter validation.
    
    Tests:
    - Valid parameter sets
    - Invalid parameters generate warnings
    - Malicious query handling
    """
    print_test_header("validate_search_params()")
    
    # Test 1: Valid parameters
    params1 = {
        'query': 'running shoes',
        'min_price': 20,
        'max_price': 100,
        'min_rating': 4.0,
        'limit': 10
    }
    validated1, warnings1 = validate_search_params(params1)
    
    test1_passed = (
        validated1['query'] == 'running shoes' and
        validated1['min_price'] == 20.0 and
        validated1['max_price'] == 100.0 and
        validated1['min_rating'] == 4.0 and
        validated1['limit'] == 10 and
        len(warnings1) == 0
    )
    print_result("Valid parameters (no warnings)", test1_passed, f"Warnings: {warnings1}")
    results.add_result("validate_search_params: valid params", test1_passed)
    
    # Test 2: Invalid price generates warning
    params2 = {'min_price': -50}
    validated2, warnings2 = validate_search_params(params2)
    
    test2_passed = len(warnings2) > 0
    print_result("Invalid price generates warning", test2_passed, f"Warnings: {warnings2}")
    results.add_result("validate_search_params: invalid price warning", test2_passed)
    
    # Test 3: Malicious query rejected
    params3 = {'query': '<script>bad</script>'}
    validated3, warnings3 = validate_search_params(params3)
    
    test3_passed = validated3['query'] == '' and len(warnings3) > 0
    print_result("Malicious query rejected", test3_passed, 
                 f"Query: '{validated3['query']}', Warnings: {warnings3}")
    results.add_result("validate_search_params: malicious query", test3_passed)
    
    # Test 4: Extra params passed through
    params4 = {'query': 'shoes', 'category': 'footwear', 'custom_field': 'value'}
    validated4, warnings4 = validate_search_params(params4)
    
    test4_passed = validated4.get('category') == 'footwear' and validated4.get('custom_field') == 'value'
    print_result("Extra params passed through", test4_passed)
    results.add_result("validate_search_params: pass through", test4_passed)


# ================================================================
# Test: clean_text_for_display
# ================================================================
def test_clean_text_for_display():
    """
    Test text cleaning for display.
    
    Tests:
    - HTML escaping
    - Whitespace normalization
    - Truncation with ellipsis
    """
    print_test_header("clean_text_for_display()")
    
    test_cases = [
        ("Normal text", None, "Normal text", "No cleaning needed"),
        ("<b>Bold</b>", None, "&lt;b&gt;Bold&lt;/b&gt;", "HTML escape"),
        ("Multiple   spaces", None, "Multiple spaces", "Normalize spaces"),
        ("Long text here", 5, "Lo...", "Truncation with ellipsis"),
        ("", None, "", "Empty string"),
        ("  Trimmed  ", None, "Trimmed", "Trim whitespace"),
        ("Short", 10, "Short", "No truncation needed"),
        ("Exactly", 7, "Exactly", "Exact length"),
    ]
    
    for input_val, max_len, expected, description in test_cases:
        result = clean_text_for_display(input_val, max_len)
        passed = result == expected
        details = f"Expected: '{expected}', Got: '{result}'" if not passed else ""
        
        print_result(description, passed, details)
        results.add_result(f"clean_text_for_display: {description}", passed, details)


# ================================================================
# Test: extract_safe_number
# ================================================================
def test_extract_safe_number():
    """
    Test number extraction from text.
    
    Tests:
    - Price formats
    - Rating text
    - Count text
    - Edge cases
    """
    print_test_header("extract_safe_number()")
    
    test_cases = [
        ("$50.99", 50.99, "Price format"),
        ("Rating: 4.5", 4.5, "Rating text"),
        ("100 reviews", 100.0, "Count text"),
        ("No numbers", None, "No numbers"),
        ("", None, "Empty string"),
        (None, None, "None input"),
        ("First 10 then 20", 10.0, "Multiple numbers (extracts first)"),
        ("Price is 0", 0.0, "Zero value"),
        ("Temperature: -5 degrees", 5.0, "Extracts positive part"),
        ("3.14159", 3.14159, "Decimal number"),
    ]
    
    for input_val, expected, description in test_cases:
        result = extract_safe_number(input_val)
        passed = result == expected
        details = f"Expected: {expected}, Got: {result}" if not passed else ""
        
        print_result(description, passed, details)
        results.add_result(f"extract_safe_number: {description}", passed, details)


# ================================================================
# Main Test Runner
# ================================================================
def main():
    """Run all validation tests and generate report."""
    print("\n" + "=" * 70)
    print("VALIDATION MODULE TESTS")
    print("src/utils/validation.py")
    print("For Graduation Thesis - December 2025")
    print("=" * 70)
    
    # Run all tests
    test_validate_query()
    test_sanitize_query()
    test_is_potentially_malicious()
    test_validate_price()
    test_validate_rating()
    test_validate_limit()
    test_validate_asin()
    test_validate_search_params()
    test_clean_text_for_display()
    test_extract_safe_number()
    
    # Print summary
    all_passed = results.print_summary()
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
