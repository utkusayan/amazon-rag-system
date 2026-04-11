"""Quick test for experience query classification."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dotenv import load_dotenv
load_dotenv()

from src.llm.llm_client import LLMClient

def main():
    llm = LLMClient()
    
    test_queries = [
        'is it comfortable',
        'is it comfortable?',
        'are these shoes comfortable',
        'is this shoe comfortable',
        'how is the comfort',
        'does it run small',
        'what about the fit',
        'how durable is it',
        'is the material good',
        'what do customers say about it',
    ]
    
    print('Testing experience queries:')
    print('=' * 60)
    
    correct = 0
    for q in test_queries:
        result = llm.classify_query(q, use_cache=False)
        status = 'OK' if result['query_type'] == 'experience' else 'MISS'
        if result['query_type'] == 'experience':
            correct += 1
        qtype = result['query_type']
        conf = result['confidence']
        print(f'[{status}] "{q}" -> {qtype} ({conf:.2f})')
    
    print('=' * 60)
    print(f'Results: {correct}/{len(test_queries)} ({100*correct/len(test_queries):.1f}%)')

if __name__ == '__main__':
    main()
