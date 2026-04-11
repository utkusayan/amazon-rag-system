"""
Centralized logging configuration for the Amazon RAG system.
Provides consistent logging across all modules.
"""
import logging
import sys
from typing import Optional
from pathlib import Path


# Default log format
DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
SIMPLE_FORMAT = "%(levelname)s - %(name)s - %(message)s"
DETAILED_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    log_format: str = DEFAULT_FORMAT,
    console_output: bool = True
) -> logging.Logger:
    """
    Configure the root logger for the application.
    
    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG)
        log_file: Optional path to log file
        log_format: Log message format string
        console_output: Whether to output to console
    
    Returns:
        Configured root logger
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(log_format)
    
    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.
    
    Args:
        name: Module name (typically __name__)
    
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


def set_log_level(logger_name: str, level: int):
    """
    Set log level for a specific logger.
    
    Args:
        logger_name: Name of the logger
        level: Logging level
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)


# Pre-configured logger levels for different components
RAG_LOGGERS = {
    'src.rag.product_search': logging.INFO,
    'src.rag.review_retriever': logging.INFO,
    'src.rag.query_router': logging.INFO,
    'src.rag.rag_system': logging.INFO,
    'src.rag.context_generator': logging.DEBUG,
    'src.weaviate_setup.loader': logging.INFO,
    'src.weaviate_setup.schema': logging.INFO,
    'src.weaviate_setup.connection': logging.INFO,
}


def configure_rag_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None
):
    """
    Configure logging specifically for RAG components.
    
    Args:
        level: Base logging level
        log_file: Optional log file path
    """
    setup_logging(level=level, log_file=log_file)
    
    # Apply specific levels to RAG loggers
    for logger_name, logger_level in RAG_LOGGERS.items():
        # Use max of base level and specific level
        effective_level = max(level, logger_level)
        set_log_level(logger_name, effective_level)


class RAGLogger:
    """
    A convenience class for logging RAG operations with context.
    """
    
    def __init__(self, name: str):
        """
        Initialize RAG logger.
        
        Args:
            name: Logger name
        """
        self.logger = logging.getLogger(name)
    
    def log_search(
        self,
        search_type: str,
        query: str,
        result_count: int,
        filters: Optional[dict] = None
    ):
        """
        Log a search operation.
        
        Args:
            search_type: Type of search (bm25, vector, rrf)
            query: Search query
            result_count: Number of results
            filters: Optional filters applied
        """
        filter_str = f" with filters {filters}" if filters else ""
        self.logger.info(
            f"[{search_type.upper()}] Query: '{query[:50]}{'...' if len(query) > 50 else ''}'{filter_str} -> {result_count} results"
        )
    
    def log_error(self, operation: str, error: Exception, context: Optional[dict] = None):
        """
        Log an error with context.
        
        Args:
            operation: Operation that failed
            error: Exception that occurred
            context: Optional context dictionary
        """
        context_str = f" | Context: {context}" if context else ""
        self.logger.error(f"[{operation}] {type(error).__name__}: {error}{context_str}")
    
    def log_query_routing(self, query: str, query_type: str, params: dict):
        """
        Log query routing decision.
        
        Args:
            query: Original query
            query_type: Detected query type
            params: Extracted parameters
        """
        self.logger.debug(
            f"[ROUTING] '{query[:30]}{'...' if len(query) > 30 else ''}' -> type={query_type}, params={params}"
        )
    
    def log_context_generation(self, product_count: int, review_count: int, token_count: int):
        """
        Log context generation.
        
        Args:
            product_count: Number of products in context
            review_count: Total number of reviews
            token_count: Estimated token count
        """
        self.logger.debug(
            f"[CONTEXT] Generated context: {product_count} products, {review_count} reviews, ~{token_count} tokens"
        )
