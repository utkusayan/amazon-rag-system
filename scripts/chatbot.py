"""
Interactive Chatbot for Amazon Product Search and Reviews.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import weaviate
from src.rag.rag_system import RAGSystemWithLLM
from config.config import (
    WEAVIATE_CONFIG,
    RAG_CONFIG,
    CHATBOT_CONFIG,
    LLM_CONFIG
)


class AmazonChatbot:
    """Interactive chatbot for Amazon product search."""
    
    def __init__(self, use_llm: bool = True):
        """Initialize chatbot."""
        self.client = None
        self.rag = None
        self.conversation_history = []
        self.max_history = CHATBOT_CONFIG['max_conversation_history']
        self.use_llm = use_llm
        
    def connect(self):
        """Connect to Weaviate."""
        try:
            self.client = weaviate.connect_to_local(
                host=WEAVIATE_CONFIG['host'],
                port=WEAVIATE_CONFIG['port'],
                grpc_port=WEAVIATE_CONFIG['grpc_port']
            )
            
            # Initialize RAG system with LLM
            self.rag = RAGSystemWithLLM(
                client=self.client,
                max_products=RAG_CONFIG['max_products'],
                max_reviews_per_product=RAG_CONFIG['max_reviews_per_product'],
                max_context_tokens=RAG_CONFIG['max_context_tokens'],
                min_rating_default=RAG_CONFIG['min_rating_default'],
                search_limit=RAG_CONFIG['search_limit'],
                use_compact_mode=RAG_CONFIG['use_compact_mode'],
                use_llm=self.use_llm
            )
            
            llm_status = "enabled" if self.use_llm else "disabled"
            print(f"✓ Connected to Weaviate successfully! (LLM: {llm_status})")
            return True
            
        except Exception as e:
            print(f"✗ Failed to connect to Weaviate: {e}")
            print("\nMake sure Weaviate is running:")
            print("  docker compose up -d")
            return False
    
    def disconnect(self):
        """Disconnect from Weaviate."""
        if self.client:
            self.client.close()
            print("\n✓ Disconnected from Weaviate")
    
    def add_to_history(self, user_query: str, response: dict):
        """Add interaction to conversation history."""
        self.conversation_history.append({
            'query': user_query,
            'response': response
        })
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def display_response(self, response: dict):
        """Display formatted response to user."""
        response_type = response['type']
        
        # Display LLM-generated natural language response
        print(f"{response['response']}")
        
        # Show token usage if LLM was used
        if self.use_llm and response.get('tokens_used'):
            tokens = response['tokens_used']
            model = response.get('model', 'unknown')
            print(f"\n💡 Token usage: {tokens} tokens (Model: {model})")
        
        # For simple responses, just show the text
        if response_type in ['greeting', 'thank_you', 'faq', 'no_results', 'error']:
            print()
            return
        
        # For product search, show additional structured details
        if response_type == 'product_search':
            products = response['products']
            reviews_by_product = response.get('reviews_by_product', {})
            
            for i, product in enumerate(products, 1):
                print(f"\n{'='*70}")
                print(f"Product {i}: {product['title']}")
                print(f"{'='*70}")
                print(f"Price: ${product['price']:.2f}")
                print(f"Rating: {product['average_rating']:.1f}/5.0 ({product['rating_number']:,} ratings)")
                
                # Show features if available
                features = product.get('features', [])
                if features:
                    print(f"\nKey Features:")
                    for feature in features[:3]:
                        print(f"  • {feature[:80]}...")
                
                # Show top reviews
                reviews = reviews_by_product.get(product['parent_asin'], [])
                if reviews:
                    print(f"\nTop Customer Reviews:")
                    for j, review in enumerate(reviews[:3], 1):
                        print(f"\n  Review {j} ({review['rating']}/5 stars):")
                        review_text = review['text']
                        # Display first 200 chars
                        if len(review_text) > 200:
                            print(f"  {review_text[:200]}...")
                        else:
                            print(f"  {review_text}")
                        
                        if review.get('verified_purchase'):
                            print(f"  ✓ Verified Purchase")
                        
                        helpful_vote = review.get('helpful_vote', 0)
                        if helpful_vote > 0:
                            print(f"  👍 {helpful_vote} people found this helpful")
            
            print(f"\n{'='*70}")
            print(f"Total products found: {response['total_results']}")
            if not self.use_llm:
                print(f"Context tokens: {response['token_count']}")
            print(f"{'='*70}\n")
    
    def show_help(self):
        """Show help information."""
        print("\n" + "="*70)
        print("AMAZON SHOPPING ASSISTANT - HELP")
        print("="*70)
        llm_status = "(AI-powered 🤖)" if self.use_llm else "(Standard mode)"
        print(f"\nMode: {llm_status}")
        print("\nWhat I can do:")
        print("  • Find products based on your search")
        print("  • Provide personalized recommendations")
        print("  • Create outfit and styling suggestions")
        print("  • Filter by price (e.g., 'under $50', '$20-$80')")
        print("  • Filter by rating (e.g., '4+ stars', 'highly rated')")
        print("  • Answer questions about returns, shipping, tracking")
        print("\nExample queries:")
        print("  • 'I need a comfortable blue dress for summer under $50'")
        print("  • 'Find running shoes with excellent reviews'")
        print("  • 'Create a stylish summer outfit for a beach party'")
        print("  • 'Wireless headphones between $30 and $80 for gym'")
        print("  • 'What is the return policy?'")
        print("  • 'How do I track my order?'")
        print("\nCommands:")
        print("  • 'help' - Show this help message")
        print("  • 'history' - Show recent conversation")
        print("  • 'clear' - Clear conversation history")
        print("  • 'exit' or 'quit' - Exit chatbot")
        print("="*70 + "\n")
    
    def show_history(self):
        """Show conversation history."""
        if not self.conversation_history:
            print("\nNo conversation history yet.\n")
            return
        
        print("\n" + "="*70)
        print("CONVERSATION HISTORY")
        print("="*70)
        
        for i, item in enumerate(self.conversation_history, 1):
            print(f"\n{i}. You: {item['query']}")
            print(f"   Bot: {item['response']['response'][:100]}...")
        
        print("\n" + "="*70 + "\n")
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        print("\n✓ Conversation history cleared.\n")
    
    def run(self):
        """Run interactive chatbot loop."""
        # Welcome message
        print("\n" + "="*70)
        print("AMAZON SHOPPING ASSISTANT")
        if self.use_llm:
            print("Powered by AI 🤖")
        print("="*70)
        print(f"\n{CHATBOT_CONFIG['welcome_message']}")
        print("\nType 'help' for usage instructions or 'exit' to quit.\n")
        
        # Connect to Weaviate
        if not self.connect():
            return
        
        # Main conversation loop
        try:
            while True:
                # Get user input
                user_input = input("You: ").strip()
                
                # Check for empty input
                if not user_input:
                    continue
                
                # Check for commands
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print(f"\n{CHATBOT_CONFIG['goodbye_message']}\n")
                    break
                
                if user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                if user_input.lower() == 'history':
                    self.show_history()
                    continue
                
                if user_input.lower() == 'clear':
                    self.clear_history()
                    continue
                
                # Process query through RAG system
                try:
                    print("\nBot: ", end='', flush=True)
                    response = self.rag.process_query(user_input)
                    
                    # Add to history
                    self.add_to_history(user_input, response)
                    
                    # Display response
                    self.display_response(response)
                    
                except Exception as e:
                    print(f"\n{CHATBOT_CONFIG['error_message']}")
                    print(f"Error details: {e}\n")
        
        except KeyboardInterrupt:
            print(f"\n\n{CHATBOT_CONFIG['goodbye_message']}\n")
        
        finally:
            self.disconnect()


def main():
    """Main entry point."""
    chatbot = AmazonChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()
