#!/usr/bin/env python3
"""
Thesis Visualization Script - Amazon RAG System

Generates publication-ready charts and graphs for thesis documentation.

Requirements:
    pip install matplotlib seaborn pandas

Run with: python scripts/thesis_visualizations.py
"""
import os
import sys
import csv
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Output directory
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'charts')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Style settings for thesis
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'primary': '#2563eb',    # Blue
    'secondary': '#16a34a',  # Green
    'tertiary': '#dc2626',   # Red
    'quaternary': '#9333ea', # Purple
    'neutral': '#6b7280'     # Gray
}


def load_csv(filename: str) -> list:
    """Load CSV file from data directory."""
    filepath = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', filename)
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)


def create_search_comparison_chart():
    """Create bar chart comparing search methods."""
    print("Creating search comparison chart...")
    
    try:
        data = load_csv('search_comparison.csv')
    except FileNotFoundError:
        print("  Warning: search_comparison.csv not found, using sample data")
        data = [
            {'Method': 'BM25', 'Avg Time (ms)': '2.9', 'Avg Results': '10.0'},
            {'Method': 'VECTOR', 'Avg Time (ms)': '469.6', 'Avg Results': '10.0'},
            {'Method': 'RRF', 'Avg Time (ms)': '435.1', 'Avg Results': '10.0'}
        ]
    
    methods = [d['Method'] for d in data]
    times = [float(d['Avg Time (ms)']) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(methods, times, color=[COLORS['primary'], COLORS['secondary'], COLORS['tertiary']], 
                  edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, time in zip(bars, times):
        height = bar.get_height()
        ax.annotate(f'{time:.1f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Search Method', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Response Time (ms)', fontsize=12, fontweight='bold')
    ax.set_title('Search Method Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    
    # Add description box
    textstr = 'BM25: Keyword-based\nVector: Semantic embeddings\nRRF: Hybrid fusion (k=60)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.98, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'search_comparison.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_classification_comparison_chart():
    """Create grouped bar chart comparing classification methods."""
    print("Creating classification comparison chart...")
    
    try:
        data = load_csv('classification_comparison.csv')
    except FileNotFoundError:
        print("  Warning: classification_comparison.csv not found, using sample data")
        data = [
            {'Method': 'Rule Based', 'Accuracy': '71.2%', 'F1-Score': '0.723', 'Avg Time (ms)': '2.9'},
            {'Method': 'Llm Based', 'Accuracy': '90.0%', 'F1-Score': '0.844', 'Avg Time (ms)': '2362.3'},
            {'Method': 'Hybrid', 'Accuracy': '90.0%', 'F1-Score': '0.844', 'Avg Time (ms)': '2362.3'}
        ]
    
    methods = [d['Method'] for d in data]
    accuracy = [float(d['Accuracy'].replace('%', '')) for d in data]
    f1_scores = [float(d['F1-Score']) * 100 for d in data]  # Convert to percentage
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Chart 1: Accuracy & F1-Score
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, accuracy, width, label='Accuracy (%)', 
                    color=COLORS['primary'], edgecolor='white')
    bars2 = ax1.bar(x + width/2, f1_scores, width, label='F1-Score (%)', 
                    color=COLORS['secondary'], edgecolor='white')
    
    ax1.set_xlabel('Classification Method', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Classification Accuracy Comparison', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 100)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    # Chart 2: Response Time (log scale)
    times = [float(d['Avg Time (ms)']) for d in data]
    bars3 = ax2.bar(methods, times, color=[COLORS['primary'], COLORS['tertiary'], COLORS['quaternary']],
                    edgecolor='white', linewidth=2)
    
    ax2.set_xlabel('Classification Method', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Average Response Time (ms)', fontsize=12, fontweight='bold')
    ax2.set_title('Classification Latency Comparison', fontsize=14, fontweight='bold', pad=20)
    ax2.set_yscale('log')
    
    for bar, time in zip(bars3, times):
        height = bar.get_height()
        ax2.annotate(f'{time:.1f} ms', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'classification_comparison.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_per_class_accuracy_chart():
    """Create horizontal bar chart for per-class accuracy."""
    print("Creating per-class accuracy chart...")
    
    try:
        data = load_csv('classification_per_class.csv')
    except FileNotFoundError:
        print("  Warning: classification_per_class.csv not found, using sample data")
        data = [
            {'Query Type': 'greeting', 'Accuracy': '100.0%'},
            {'Query Type': 'thanks', 'Accuracy': '100.0%'},
            {'Query Type': 'goodbye', 'Accuracy': '100.0%'},
            {'Query Type': 'faq', 'Accuracy': '100.0%'},
            {'Query Type': 'product', 'Accuracy': '100.0%'},
            {'Query Type': 'comparison', 'Accuracy': '100.0%'},
            {'Query Type': 'creative', 'Accuracy': '100.0%'},
            {'Query Type': 'recency', 'Accuracy': '100.0%'},
            {'Query Type': 'review_quality', 'Accuracy': '100.0%'},
            {'Query Type': 'aspect', 'Accuracy': '60.0%'},
            {'Query Type': 'experience', 'Accuracy': '60.0%'}
        ]
    
    query_types = [d['Query Type'] for d in data]
    accuracies = [float(d['Accuracy'].replace('%', '')) for d in data]
    
    # Sort by accuracy
    sorted_data = sorted(zip(query_types, accuracies), key=lambda x: x[1], reverse=True)
    query_types, accuracies = zip(*sorted_data)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Color based on accuracy
    colors = [COLORS['primary'] if acc >= 90 else COLORS['secondary'] if acc >= 70 else COLORS['tertiary'] 
              for acc in accuracies]
    
    bars = ax.barh(query_types, accuracies, color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        width = bar.get_width()
        ax.annotate(f'{acc:.1f}%',
                    xy=(width, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha='left', va='center',
                    fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Query Type', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Classification Accuracy (LLM-based)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, 110)
    
    # Add legend
    legend_patches = [
        mpatches.Patch(color=COLORS['primary'], label='≥90% (Excellent)'),
        mpatches.Patch(color=COLORS['secondary'], label='70-89% (Good)'),
        mpatches.Patch(color=COLORS['tertiary'], label='<70% (Needs Improvement)')
    ]
    ax.legend(handles=legend_patches, loc='lower right')
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'per_class_accuracy.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_multi_intent_chart():
    """Create chart for multi-intent detection results."""
    print("Creating multi-intent detection chart...")
    
    try:
        data = load_csv('multi_intent_results.csv')
    except FileNotFoundError:
        print("  Warning: multi_intent_results.csv not found, using sample data")
        data = [
            {'Metric': 'Primary Intent', 'Correct': '11', 'Total': '15', 'Accuracy': '73.3%'},
            {'Metric': 'Secondary Intent', 'Correct': '15', 'Total': '15', 'Accuracy': '100.0%'},
            {'Metric': 'Both Correct', 'Correct': '11', 'Total': '15', 'Accuracy': '73.3%'}
        ]
    
    metrics = [d['Metric'] for d in data]
    accuracies = [float(d['Accuracy'].replace('%', '')) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['quaternary']]
    bars = ax.bar(metrics, accuracies, color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.annotate(f'{acc:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=14, fontweight='bold')
    
    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Multi-Intent Detection Accuracy', fontsize=14, fontweight='bold', pad=20)
    ax.set_ylim(0, 110)
    
    # Add reference line at 100%
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    # Add explanation box
    textstr = 'Multi-intent: "Hi! Find me shoes"\n→ Primary: product search\n→ Secondary: greeting'
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    ax.text(0.98, 0.25, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'multi_intent_detection.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_context_aware_chart():
    """Create chart for context-aware classification results."""
    print("Creating context-aware classification chart...")
    
    try:
        data = load_csv('context_aware_results.csv')
    except FileNotFoundError:
        print("  Warning: context_aware_results.csv not found, using sample data")
        data = [
            {'Metric': 'Query Type', 'Correct': '10', 'Total': '15', 'Accuracy': '66.7%'},
            {'Metric': 'Refers to Previous', 'Correct': '12', 'Total': '15', 'Accuracy': '80.0%'},
            {'Metric': 'Context Resolution', 'Correct': '13', 'Total': '15', 'Accuracy': '86.7%'}
        ]
    
    metrics = [d['Metric'] for d in data]
    accuracies = [float(d['Accuracy'].replace('%', '')) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = [COLORS['tertiary'], COLORS['secondary'], COLORS['primary']]
    bars = ax.bar(metrics, accuracies, color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.annotate(f'{acc:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=14, fontweight='bold')
    
    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Context-Aware Classification Performance', fontsize=14, fontweight='bold', pad=20)
    ax.set_ylim(0, 110)
    
    # Add reference line at 100%
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    # Add explanation box
    textstr = 'Context-aware handles follow-ups:\nUser: "Find Nike shoes"\nUser: "What about Adidas?"\n→ Resolves to: "Adidas shoes"'
    props = dict(boxstyle='round', facecolor='lightcyan', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='left', bbox=props)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'context_aware_classification.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_summary_dashboard():
    """Create a summary dashboard with all key metrics."""
    print("Creating summary dashboard...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Amazon RAG System - Thesis Summary Dashboard', fontsize=16, fontweight='bold', y=1.02)
    
    # 1. Search Methods (top-left)
    ax1 = axes[0, 0]
    methods = ['BM25', 'Vector', 'RRF']
    times = [2.9, 469.6, 435.1]
    bars1 = ax1.bar(methods, times, color=[COLORS['primary'], COLORS['secondary'], COLORS['tertiary']])
    ax1.set_title('Search Method Latency', fontweight='bold')
    ax1.set_ylabel('Time (ms)')
    for bar, t in zip(bars1, times):
        ax1.annotate(f'{t:.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    
    # 2. Classification Accuracy (top-right)
    ax2 = axes[0, 1]
    methods = ['Rule-Based', 'LLM-Based']
    accuracy = [71.2, 90.0]
    bars2 = ax2.bar(methods, accuracy, color=[COLORS['tertiary'], COLORS['primary']])
    ax2.set_title('Query Classification Accuracy', fontweight='bold')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(0, 100)
    for bar, acc in zip(bars2, accuracy):
        ax2.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=12, fontweight='bold')
    
    # 3. Multi-Intent (bottom-left)
    ax3 = axes[1, 0]
    metrics = ['Primary', 'Secondary', 'Both']
    values = [73.3, 100.0, 73.3]
    bars3 = ax3.bar(metrics, values, color=[COLORS['primary'], COLORS['secondary'], COLORS['quaternary']])
    ax3.set_title('Multi-Intent Detection', fontweight='bold')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_ylim(0, 110)
    for bar, v in zip(bars3, values):
        ax3.annotate(f'{v:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    
    # 4. Context-Aware (bottom-right)
    ax4 = axes[1, 1]
    metrics = ['Type', 'Reference', 'Resolution']
    values = [66.7, 80.0, 86.7]
    bars4 = ax4.bar(metrics, values, color=[COLORS['tertiary'], COLORS['secondary'], COLORS['primary']])
    ax4.set_title('Context-Aware Classification', fontweight='bold')
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_ylim(0, 110)
    for bar, v in zip(bars4, values):
        ax4.annotate(f'{v:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'summary_dashboard.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_radar_chart():
    """Create radar chart comparing all system capabilities."""
    print("Creating radar chart...")
    
    categories = ['Search Speed', 'Search Quality', 'Classification\nAccuracy', 
                  'Multi-Intent', 'Context-Aware', 'Scalability']
    
    # Normalize scores to 0-100
    rule_based = [100, 60, 71, 0, 0, 100]  # Fast but limited
    llm_based = [30, 90, 90, 73, 87, 70]   # Slower but more capable
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each category
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the loop
    
    rule_based += rule_based[:1]
    llm_based += llm_based[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # Plot data
    ax.plot(angles, rule_based, 'o-', linewidth=2, label='Rule-Based', color=COLORS['tertiary'])
    ax.fill(angles, rule_based, alpha=0.25, color=COLORS['tertiary'])
    
    ax.plot(angles, llm_based, 'o-', linewidth=2, label='LLM-Based (Hybrid)', color=COLORS['primary'])
    ax.fill(angles, llm_based, alpha=0.25, color=COLORS['primary'])
    
    # Set category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    
    # Set y-axis
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=9)
    
    ax.set_title('System Capability Comparison\nRule-Based vs LLM-Based', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'capability_radar.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def create_architecture_diagram():
    """Create a simple architecture flow diagram."""
    print("Creating architecture diagram...")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Boxes
    boxes = [
        {'pos': (1, 6), 'size': (2, 1.2), 'text': 'User Query', 'color': '#e0e7ff'},
        {'pos': (4, 6), 'size': (2.5, 1.2), 'text': 'Query Router\n(LLM/Hybrid)', 'color': '#dbeafe'},
        {'pos': (7.5, 7), 'size': (2, 1), 'text': 'Fast Patterns', 'color': '#dcfce7'},
        {'pos': (7.5, 5), 'size': (2, 1), 'text': 'LLM Classifier', 'color': '#fef3c7'},
        {'pos': (10.5, 6), 'size': (2.5, 1.2), 'text': 'Intent Type\n+ Secondary', 'color': '#f3e8ff'},
        
        {'pos': (1, 3), 'size': (2, 1.2), 'text': 'RRF Search', 'color': '#dbeafe'},
        {'pos': (4, 4), 'size': (1.5, 0.8), 'text': 'BM25', 'color': '#dcfce7'},
        {'pos': (4, 2.2), 'size': (1.5, 0.8), 'text': 'Vector', 'color': '#dcfce7'},
        {'pos': (6.5, 3), 'size': (2, 1.2), 'text': 'Rank Fusion\n(k=60)', 'color': '#fef3c7'},
        {'pos': (9.5, 3), 'size': (2, 1.2), 'text': 'Context\nGenerator', 'color': '#f3e8ff'},
        {'pos': (12, 3), 'size': (1.5, 1.2), 'text': 'LLM\nResponse', 'color': '#fee2e2'},
    ]
    
    for box in boxes:
        rect = mpatches.FancyBboxPatch(box['pos'], box['size'][0], box['size'][1],
                                        boxstyle="round,pad=0.05", 
                                        facecolor=box['color'], edgecolor='gray', linewidth=2)
        ax.add_patch(rect)
        ax.text(box['pos'][0] + box['size'][0]/2, box['pos'][1] + box['size'][1]/2,
                box['text'], ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Arrows
    arrows = [
        ((3, 6.6), (4, 6.6)),
        ((6.5, 6.6), (7.5, 7.5)),
        ((6.5, 6.6), (7.5, 5.5)),
        ((9.5, 7.5), (10.5, 6.6)),
        ((9.5, 5.5), (10.5, 6.6)),
        ((2, 3.6), (4, 4.4)),
        ((2, 3.6), (4, 2.6)),
        ((5.5, 4.4), (6.5, 3.6)),
        ((5.5, 2.6), (6.5, 3.6)),
        ((8.5, 3.6), (9.5, 3.6)),
        ((11.5, 3.6), (12, 3.6)),
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    
    ax.set_title('Amazon RAG System Architecture', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'architecture_diagram.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def main():
    """Generate all visualizations."""
    print("\n" + "=" * 60)
    print("  THESIS VISUALIZATION GENERATOR")
    print("=" * 60 + "\n")
    
    # Check matplotlib
    try:
        import matplotlib
        print(f"✓ Matplotlib version: {matplotlib.__version__}")
    except ImportError:
        print("✗ Matplotlib not found. Install with: pip install matplotlib")
        return
    
    print(f"\nOutput directory: {OUTPUT_DIR}\n")
    
    # Generate all charts
    create_search_comparison_chart()
    create_classification_comparison_chart()
    create_per_class_accuracy_chart()
    create_multi_intent_chart()
    create_context_aware_chart()
    create_summary_dashboard()
    create_radar_chart()
    create_architecture_diagram()
    
    print("\n" + "=" * 60)
    print("  ALL VISUALIZATIONS COMPLETE")
    print("=" * 60)
    print(f"\nCharts saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    for f in os.listdir(OUTPUT_DIR):
        print(f"  - {f}")
    print()


if __name__ == "__main__":
    main()
