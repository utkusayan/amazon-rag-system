"""
LLM service module for generating natural language responses.
"""
import os
import time
import json
import hashlib
from typing import Optional, Dict, Any
from openai import OpenAI, OpenAIError, RateLimitError, APITimeoutError

# Simple in-memory cache for query classifications
_classification_cache: Dict[str, Dict[str, Any]] = {}
_CACHE_MAX_SIZE = 1000


class LLMClient:
    """
    Client for interacting with OpenAI API to generate responses.
    Handles retries, error handling, and token counting.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 500,
        top_p: float = 0.9,
        timeout: int = 30,
        retry_attempts: int = 3
    ):
        """
        Initialize LLM client.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model name to use
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens in response
            top_p: Nucleus sampling parameter
            timeout: Request timeout in seconds
            retry_attempts: Number of retry attempts on failure
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=self.api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.timeout = timeout
        self.retry_attempts = retry_attempts
    
    def generate_response(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt/query
            system_prompt: Optional system prompt to guide behavior
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            model: Override default model
            **kwargs: Additional parameters for the API call
            
        Returns:
            Dictionary containing:
                - content: Generated text response
                - model: Model used
                - usage: Token usage statistics (prompt_tokens, completion_tokens, total_tokens)
                - finish_reason: Why generation stopped
        """
        # Use instance defaults if not overridden
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        model = model or self.model
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Retry logic
        last_exception = None
        for attempt in range(self.retry_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=self.top_p,
                    **kwargs
                )
                
                # Extract response data
                result = {
                    'content': response.choices[0].message.content,
                    'model': response.model,
                    'usage': {
                        'prompt_tokens': response.usage.prompt_tokens,
                        'completion_tokens': response.usage.completion_tokens,
                        'total_tokens': response.usage.total_tokens
                    },
                    'finish_reason': response.choices[0].finish_reason
                }
                
                return result
                
            except RateLimitError as e:
                last_exception = e
                if attempt < self.retry_attempts - 1:
                    # Exponential backoff
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                    continue
                    
            except APITimeoutError as e:
                last_exception = e
                if attempt < self.retry_attempts - 1:
                    time.sleep(1)
                    continue
                    
            except OpenAIError as e:
                last_exception = e
                # Don't retry on other API errors
                break
        
        # If we get here, all retries failed
        raise Exception(f"LLM generation failed after {self.retry_attempts} attempts: {last_exception}")
    
    def generate_with_messages(
        self,
        messages: list[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response using a list of messages (for multi-turn conversations).
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            model: Override default model
            **kwargs: Additional parameters for the API call
            
        Returns:
            Dictionary containing response data (same as generate_response)
        """
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        model = model or self.model
        
        last_exception = None
        for attempt in range(self.retry_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=self.top_p,
                    **kwargs
                )
                
                result = {
                    'content': response.choices[0].message.content,
                    'model': response.model,
                    'usage': {
                        'prompt_tokens': response.usage.prompt_tokens,
                        'completion_tokens': response.usage.completion_tokens,
                        'total_tokens': response.usage.total_tokens
                    },
                    'finish_reason': response.choices[0].finish_reason
                }
                
                return result
                
            except (RateLimitError, APITimeoutError) as e:
                last_exception = e
                if attempt < self.retry_attempts - 1:
                    wait_time = 2 ** attempt if isinstance(e, RateLimitError) else 1
                    time.sleep(wait_time)
                    continue
                    
            except OpenAIError as e:
                last_exception = e
                break
        
        raise Exception(f"LLM generation failed after {self.retry_attempts} attempts: {last_exception}")
    
    def count_tokens_estimate(self, text: str) -> int:
        """
        Estimate token count for text (simple approximation).
        For accurate counting, use tiktoken library.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        # Rough estimate: ~4 characters per token
        return len(text) // 4
    
    def classify_query(
        self,
        query: str,
        conversation_history: list = None,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Classify a user query using LLM with JSON output.
        Context-aware: considers conversation history for follow-up queries.
        
        Args:
            query: User query to classify
            conversation_history: Optional list of previous turns for context
                [{"role": "user"|"assistant", "content": "..."}]
            use_cache: Whether to use cached classifications
            
        Returns:
            Dictionary containing:
                - query_type: Classified type (greeting, product, experience, follow_up, etc.)
                - confidence: Confidence score 0.0-1.0
                - refers_to_previous: Whether query references previous context
                - resolved_query: Full query with context resolved
                - continuation_context: Extracted context from previous queries
                - detected_aspect: Aspect for experience queries (comfort, fit, etc.)
                - reasoning: Brief explanation
        """
        global _classification_cache
        
        # Build cache key including history context
        if use_cache:
            history_key = ""
            if conversation_history:
                # Include last 2 user messages in cache key for context-aware caching
                recent_user_msgs = [t['content'][:50] for t in conversation_history[-2:] 
                                   if t.get('role') == 'user']
                history_key = "|".join(recent_user_msgs)
            cache_key = hashlib.md5(f"{query.lower().strip()}:{history_key}".encode()).hexdigest()
            if cache_key in _classification_cache:
                cached = _classification_cache[cache_key].copy()
                cached['from_cache'] = True
                return cached
        
        # Import here to avoid circular imports
        from .prompt_templates import build_query_classification_prompt
        
        system_prompt, user_prompt = build_query_classification_prompt(query, conversation_history)
        
        # Use lower temperature for classification (more deterministic)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=150,   # Classification needs fewer tokens
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            result = json.loads(content)
            
            # Ensure required fields exist
            result.setdefault('query_type', 'product')
            result.setdefault('secondary_intent', None)  # For multi-intent queries
            result.setdefault('confidence', 0.7)
            result.setdefault('refers_to_previous', False)
            result.setdefault('resolved_query', query)  # Default to original query
            result.setdefault('search_terms', query)  # Clean search terms (default to original)
            result.setdefault('continuation_context', {})
            result.setdefault('detected_aspect', None)
            result.setdefault('reasoning', '')
            result.setdefault('from_cache', False)
            
            # Normalize query_type to valid values (14 types - experience/aspect merged)
            valid_types = [
                'greeting', 'thanks', 'goodbye', 'chitchat', 'faq',
                'product', 'experience', 'comparison',  # 'aspect' merged into 'experience'
                'creative', 'review_quality', 'recency', 'ambiguous',
                'follow_up',    # Context-dependent queries
                'out_of_scope'  # Non-fashion product requests (electronics, furniture, etc.)
            ]
            
            # Map 'aspect' to 'experience' for backward compatibility
            if result['query_type'] == 'aspect':
                result['query_type'] = 'experience'
            
            if result['query_type'] not in valid_types:
                result['query_type'] = 'product'
                result['confidence'] = 0.5
            
            # Normalize secondary_intent to valid values
            valid_secondary = ['greeting', 'thanks', 'goodbye', None]
            if result['secondary_intent'] not in valid_secondary:
                result['secondary_intent'] = None
            
            # Cache result
            if use_cache:
                if len(_classification_cache) >= _CACHE_MAX_SIZE:
                    # Clear oldest half of cache
                    keys_to_remove = list(_classification_cache.keys())[:_CACHE_MAX_SIZE // 2]
                    for k in keys_to_remove:
                        del _classification_cache[k]
                _classification_cache[cache_key] = result
            
            return result
            
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return {
                'query_type': 'product',
                'secondary_intent': None,
                'confidence': 0.5,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'reasoning': 'JSON parsing failed, defaulting to product',
                'from_cache': False
            }
        except Exception as e:
            # Fallback on any error
            return {
                'query_type': 'product',
                'secondary_intent': None,
                'confidence': 0.5,
                'refers_to_previous': False,
                'resolved_query': query,
                'continuation_context': {},
                'detected_aspect': None,
                'reasoning': f'LLM classification failed: {str(e)}',
                'from_cache': False
            }


def create_llm_client(config: Dict[str, Any]) -> LLMClient:
    """
    Factory function to create LLM client from configuration.
    
    Args:
        config: Configuration dictionary with LLM settings
        
    Returns:
        Configured LLMClient instance
    """
    return LLMClient(
        api_key=config.get('api_key'),
        model=config.get('model', 'gpt-3.5-turbo'),
        temperature=config.get('temperature', 0.7),
        max_tokens=config.get('max_tokens', 500),
        top_p=config.get('top_p', 0.9),
        timeout=config.get('timeout', 30),
        retry_attempts=config.get('retry_attempts', 3)
    )
