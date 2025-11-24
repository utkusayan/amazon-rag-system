"""
LLM service module for generating natural language responses.
"""
import os
import time
from typing import Optional, Dict, Any
from openai import OpenAI, OpenAIError, RateLimitError, APITimeoutError


class LLMClient:
    """
    Client for interacting with OpenAI API to generate responses.
    Handles retries, error handling, and token counting.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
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
