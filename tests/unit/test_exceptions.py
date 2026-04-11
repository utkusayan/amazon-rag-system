"""
Unit Tests for Exceptions Module.

Tests custom exceptions in src/exceptions.py
for the graduation thesis requirements.

Author: Amazon RAG System Project
Date: December 2025

Run with: python tests/unit/test_exceptions.py
"""
import sys
import os

# Add project root to path (tests/unit -> tests -> project_root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.exceptions import (
    RAGSystemError,
    WeaviateConnectionError,
    SearchError,
    LLMError,
    LLMConnectionError,
    LLMResponseError,
    LLMRateLimitError,
    QueryProcessingError,
    ValidationError,
    ConfigurationError,
    DataLoadingError,
    NoResultsError,
    create_error_response,
)


# ================================================================
# Test Results Tracking
# ================================================================
class TestResults:
    """
    Test results tracker for comprehensive reporting.
    """
    
    def __init__(self):
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.failures = []
    
    def add_result(self, test_name: str, passed: bool, details: str = ""):
        """Add a test result."""
        self.total += 1
        if passed:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append((test_name, details))
    
    def print_summary(self):
        """Print comprehensive test summary."""
        print("\n" + "=" * 70)
        print("TEST SUMMARY - EXCEPTIONS MODULE")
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
    if details:
        print(f"         {details}")


# ================================================================
# Test: RAGSystemError Base Class
# ================================================================
def test_base_exception():
    """
    Test RAGSystemError base class.
    
    Tests:
    - Exception creation
    - Message storage
    - Details storage
    - to_dict() method
    """
    print_test_header("RAGSystemError Base Class")
    
    # Test 1: Creation with message
    error = RAGSystemError("Test error message")
    passed = str(error) == "Test error message"
    print_result("Exception message", passed, f"message='{str(error)}'")
    results.add_result("RAGSystemError: message", passed)
    
    # Test 2: Creation with details
    error = RAGSystemError("Error", {"key": "value", "count": 42})
    passed = error.details == {"key": "value", "count": 42}
    print_result("Exception details", passed, f"details={error.details}")
    results.add_result("RAGSystemError: details", passed)
    
    # Test 3: to_dict() error_type
    error = RAGSystemError("Test", {"data": "info"})
    error_dict = error.to_dict()
    passed = error_dict['error_type'] == 'RAGSystemError'
    print_result("to_dict() error_type", passed, f"error_type={error_dict['error_type']}")
    results.add_result("RAGSystemError: to_dict type", passed)
    
    # Test 4: to_dict() message
    passed = error_dict['message'] == "Test"
    print_result("to_dict() message", passed, f"message={error_dict['message']}")
    results.add_result("RAGSystemError: to_dict message", passed)
    
    # Test 5: to_dict() details
    passed = error_dict['details'] == {"data": "info"}
    print_result("to_dict() details", passed, f"details={error_dict['details']}")
    results.add_result("RAGSystemError: to_dict details", passed)
    
    # Test 6: Default details is empty dict
    error2 = RAGSystemError("No details")
    passed = error2.details == {}
    print_result("Default details is empty dict", passed)
    results.add_result("RAGSystemError: default details", passed)


# ================================================================
# Test: Exception Inheritance
# ================================================================
def test_exception_inheritance():
    """
    Test that all custom exceptions inherit from RAGSystemError.
    
    Tests:
    - Each exception inherits from RAGSystemError
    - Each exception can be caught as RAGSystemError
    - Inheritance chain is correct
    """
    print_test_header("Exception Inheritance")
    
    exception_classes = [
        (WeaviateConnectionError, "WeaviateConnectionError"),
        (SearchError, "SearchError"),
        (LLMError, "LLMError"),
        (LLMConnectionError, "LLMConnectionError"),
        (LLMResponseError, "LLMResponseError"),
        (LLMRateLimitError, "LLMRateLimitError"),
        (QueryProcessingError, "QueryProcessingError"),
        (ValidationError, "ValidationError"),
        (ConfigurationError, "ConfigurationError"),
        (DataLoadingError, "DataLoadingError"),
        (NoResultsError, "NoResultsError"),
    ]
    
    for ExceptionClass, name in exception_classes:
        # Test inheritance
        try:
            raise ExceptionClass(f"Test {name}")
        except RAGSystemError as e:
            passed = True
            error_type = e.to_dict()['error_type']
            print_result(f"{name} inherits from RAGSystemError", passed, f"type={error_type}")
            results.add_result(f"Inheritance: {name}", passed)
        except Exception:
            passed = False
            print_result(f"{name} inherits from RAGSystemError", passed)
            results.add_result(f"Inheritance: {name}", passed)
    
    # Test LLM exception sub-hierarchy
    try:
        raise LLMConnectionError("Connection failed")
    except LLMError as e:
        passed = True
        print_result("LLMConnectionError -> LLMError", passed)
        results.add_result("Inheritance: LLM hierarchy", passed)
    except Exception:
        passed = False
        print_result("LLMConnectionError -> LLMError", passed)
        results.add_result("Inheritance: LLM hierarchy", passed)


# ================================================================
# Test: Exception-Specific Fields
# ================================================================
def test_exception_specific_fields():
    """
    Test that exceptions have their specific fields.
    
    Tests:
    - SearchError.search_type
    - LLMRateLimitError.retry_after
    - ValidationError.field
    - QueryProcessingError.query_type
    - ConfigurationError.config_key
    - DataLoadingError.source
    - NoResultsError.query
    """
    print_test_header("Exception-Specific Fields")
    
    # Test 1: SearchError.search_type
    err = SearchError("Search failed", search_type="vector")
    passed = err.search_type == "vector"
    print_result("SearchError.search_type", passed, f"search_type={err.search_type}")
    results.add_result("Specific fields: SearchError.search_type", passed)
    
    # Also check it's in details
    passed = err.to_dict()['details'].get('search_type') == "vector"
    print_result("SearchError.search_type in details", passed)
    results.add_result("Specific fields: SearchError details", passed)
    
    # Test 2: LLMRateLimitError.retry_after
    err = LLMRateLimitError("Rate limited", retry_after=60)
    passed = err.retry_after == 60
    print_result("LLMRateLimitError.retry_after", passed, f"retry_after={err.retry_after}")
    results.add_result("Specific fields: LLMRateLimitError.retry_after", passed)
    
    # Test 3: ValidationError.field
    err = ValidationError("Invalid input", field="query")
    passed = err.field == "query"
    print_result("ValidationError.field", passed, f"field={err.field}")
    results.add_result("Specific fields: ValidationError.field", passed)
    
    # Test 4: QueryProcessingError.query_type
    err = QueryProcessingError("Processing failed", query_type="comparison")
    passed = err.query_type == "comparison"
    print_result("QueryProcessingError.query_type", passed, f"query_type={err.query_type}")
    results.add_result("Specific fields: QueryProcessingError.query_type", passed)
    
    # Test 5: ConfigurationError.config_key
    err = ConfigurationError("Config invalid", config_key="OPENAI_API_KEY")
    passed = err.config_key == "OPENAI_API_KEY"
    print_result("ConfigurationError.config_key", passed, f"config_key={err.config_key}")
    results.add_result("Specific fields: ConfigurationError.config_key", passed)
    
    # Test 6: DataLoadingError.source
    err = DataLoadingError("Load failed", source="products.jsonl")
    passed = err.source == "products.jsonl"
    print_result("DataLoadingError.source", passed, f"source={err.source}")
    results.add_result("Specific fields: DataLoadingError.source", passed)
    
    # Test 7: NoResultsError.query
    err = NoResultsError("No results", query="blue running shoes")
    passed = err.query == "blue running shoes"
    print_result("NoResultsError.query", passed, f"query={err.query}")
    results.add_result("Specific fields: NoResultsError.query", passed)


# ================================================================
# Test: Default Messages
# ================================================================
def test_default_messages():
    """
    Test that exceptions have sensible default messages.
    """
    print_test_header("Default Messages")
    
    test_cases = [
        (WeaviateConnectionError(), "connect", "WeaviateConnectionError"),
        (SearchError(), "Search", "SearchError"),
        (LLMConnectionError(), "connect", "LLMConnectionError"),
        (LLMResponseError(), "response", "LLMResponseError"),
        (LLMRateLimitError(), "rate limit", "LLMRateLimitError"),
        (ValidationError(), "Validation", "ValidationError"),
        (ConfigurationError(), "Configuration", "ConfigurationError"),
        (DataLoadingError(), "loading", "DataLoadingError"),
        (NoResultsError(), "No results", "NoResultsError"),
    ]
    
    for error, keyword, name in test_cases:
        passed = keyword.lower() in str(error).lower()
        print_result(f"{name} default message", passed, f"message='{str(error)}'")
        results.add_result(f"Default message: {name}", passed)


# ================================================================
# Test: create_error_response
# ================================================================
def test_create_error_response():
    """
    Test error response creation function.
    
    Tests:
    - Response structure
    - User-friendly messages
    - Handling of RAGSystemError
    - Handling of generic exceptions
    """
    print_test_header("create_error_response()")
    
    # Test 1: Response with RAGSystemError
    error = SearchError("Search failed", search_type="bm25")
    response = create_error_response(error, query_info={'query': 'test'})
    
    passed = response['type'] == 'error'
    print_result("Response type is 'error'", passed)
    results.add_result("create_error_response: type", passed)
    
    # Test 2: Has user-friendly message
    passed = 'response' in response and len(response['response']) > 0
    print_result("Has user-friendly message", passed, f"msg='{response['response'][:50]}...'")
    results.add_result("create_error_response: message", passed)
    
    # Test 3: Empty products list
    passed = response['products'] == []
    print_result("Empty products list", passed)
    results.add_result("create_error_response: products", passed)
    
    # Test 4: Zero tokens used
    passed = response['tokens_used'] == 0
    print_result("Zero tokens used", passed)
    results.add_result("create_error_response: tokens", passed)
    
    # Test 5: Query info passed through
    passed = response['query_info'] == {'query': 'test'}
    print_result("Query info passed through", passed)
    results.add_result("create_error_response: query_info", passed)
    
    # Test 6: Error details included
    passed = 'error_details' in response and response['error_details']['error_type'] == 'SearchError'
    print_result("Error details included", passed)
    results.add_result("create_error_response: error_details", passed)
    
    # Test 7: Generic exception handling
    generic_error = ValueError("Generic error")
    response2 = create_error_response(generic_error)
    passed = response2['type'] == 'error' and 'error_details' in response2
    print_result("Generic exception handled", passed, 
                 f"error_type={response2['error_details']['error_type']}")
    results.add_result("create_error_response: generic", passed)


# ================================================================
# Test: User-Friendly Messages
# ================================================================
def test_user_friendly_messages():
    """
    Test that create_error_response generates appropriate user-friendly messages.
    """
    print_test_header("User-Friendly Messages")
    
    test_cases = [
        (WeaviateConnectionError(), "database", "Database connection error"),
        (LLMConnectionError(), "response", "LLM connection error"),
        (LLMRateLimitError(), "busy", "Rate limit error"),
        (SearchError(), "search", "Search error"),
        (ValidationError(), "understand", "Validation error"),
        (NoResultsError(), "find", "No results error"),
        (QueryProcessingError(), "processing", "Query processing error"),
    ]
    
    for error, keyword, desc in test_cases:
        response = create_error_response(error)
        passed = keyword.lower() in response['response'].lower()
        print_result(f"{desc}: contains '{keyword}'", passed, 
                     f"msg='{response['response']}'")
        results.add_result(f"User message: {desc}", passed)


# ================================================================
# Test: Exception Raising & Catching
# ================================================================
def test_exception_raising():
    """
    Test raising and catching exceptions in realistic scenarios.
    """
    print_test_header("Exception Raising & Catching Scenarios")
    
    # Scenario 1: Database error handling
    def simulate_db_operation():
        raise WeaviateConnectionError("Cannot connect to localhost:8080")
    
    try:
        simulate_db_operation()
        passed = False
    except WeaviateConnectionError as e:
        passed = "localhost" in str(e)
        print_result("Catch database connection error", passed)
        results.add_result("Scenario: database error", passed)
    
    # Scenario 2: LLM error with retry info
    def simulate_llm_call():
        raise LLMRateLimitError("Too many requests", retry_after=30)
    
    try:
        simulate_llm_call()
        passed = False
    except LLMRateLimitError as e:
        passed = e.retry_after == 30
        print_result("Catch rate limit with retry_after", passed, f"retry_after={e.retry_after}")
        results.add_result("Scenario: rate limit", passed)
    except LLMError:
        passed = False  # Should be caught more specifically
        results.add_result("Scenario: rate limit", passed)
    
    # Scenario 3: Validation chain
    def validate_and_process(query):
        if not query or len(query) < 3:
            raise ValidationError("Query too short", field="query")
        return query.upper()
    
    try:
        validate_and_process("ab")
        passed = False
    except ValidationError as e:
        passed = e.field == "query"
        print_result("Validation with field info", passed, f"field={e.field}")
        results.add_result("Scenario: validation field", passed)
    
    # Scenario 4: Catch-all with base exception
    errors_caught = 0
    for ErrorClass in [SearchError, LLMError, ValidationError, NoResultsError]:
        try:
            raise ErrorClass("Test")
        except RAGSystemError:
            errors_caught += 1
    
    passed = errors_caught == 4
    print_result("Catch-all with RAGSystemError", passed, f"caught={errors_caught}/4")
    results.add_result("Scenario: catch-all", passed)


# ================================================================
# Test: Error Response with Traceback
# ================================================================
def test_error_response_traceback():
    """
    Test error response with traceback (debug mode).
    """
    print_test_header("Error Response with Traceback")
    
    try:
        raise SearchError("Search operation failed", search_type="rrf")
    except SearchError as e:
        response = create_error_response(e, include_traceback=True)
        
        passed = 'traceback' in response
        print_result("Traceback included when requested", passed)
        results.add_result("Traceback: included", passed)
        
        if passed:
            passed = "SearchError" in response['traceback']
            print_result("Traceback contains exception name", passed)
            results.add_result("Traceback: contains name", passed)


# ================================================================
# Main Test Runner
# ================================================================
def main():
    """Run all exception tests and generate report."""
    print("\n" + "=" * 70)
    print("EXCEPTIONS MODULE TESTS")
    print("src/exceptions.py")
    print("For Graduation Thesis - December 2025")
    print("=" * 70)
    
    # Run all tests
    test_base_exception()
    test_exception_inheritance()
    test_exception_specific_fields()
    test_default_messages()
    test_create_error_response()
    test_user_friendly_messages()
    test_exception_raising()
    test_error_response_traceback()
    
    # Print summary
    all_passed = results.print_summary()
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
