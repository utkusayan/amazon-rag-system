"""
LLM module for natural language generation.
"""
from .llm_client import LLMClient, create_llm_client
from .prompt_templates import (
    PromptTemplates,
    create_product_search_prompt,
    create_creative_prompt,
    create_faq_prompt
)

__all__ = [
    'LLMClient',
    'create_llm_client',
    'PromptTemplates',
    'create_product_search_prompt',
    'create_creative_prompt',
    'create_faq_prompt'
]
