"""
Visualization utilities for research results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from pathlib import Path


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def plot_training_curves(training_logs: Dict[str, List[float]], 
                         output_path: str = None,
                         title: str = "Training Curves"):
    """
    Plot training loss and evaluation metrics over time.
    
    Args:
        training_logs: Dictionary with 'train_loss', 'eval_loss', etc.
        output_path: Path to save figure
        title: Plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Training loss
    if 'train_loss' in training_logs:
        axes[0].plot(training_logs['train_loss'], label='Train Loss', linewidth=2)
        axes[0].set_xlabel('Steps')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # Evaluation loss
    if 'eval_loss' in training_logs:
        axes[1].plot(training_logs['eval_loss'], label='Eval Loss', color='orange', linewidth=2)
        axes[1].set_xlabel('Steps')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Evaluation Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {output_path}")
    
    plt.show()


def plot_performance_comparison(model_results: Dict[str, Dict[str, float]],
                                metrics: List[str] = None,
                                output_path: str = None,
                                title: str = "Model Performance Comparison"):
    """
    Plot bar chart comparing model performance across metrics.
    
    Args:
        model_results: Dictionary mapping model names to their metrics
        metrics: List of metrics to plot (if None, use all)
        output_path: Path to save figure
        title: Plot title
    """
    if metrics is None:
        # Get all metrics from first model
        first_model = list(model_results.values())[0]
        metrics = [k for k in first_model.keys() if isinstance(first_model[k], (int, float))]
    
    # Prepare data
    models = list(model_results.keys())
    n_metrics = len(metrics)
    n_models = len(models)
    
    # Create subplots
    fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metrics):
        values = [model_results[model].get(metric, 0) for model in models]
        
        # Create bar plot
        bars = axes[idx].bar(range(n_models), values, color=sns.color_palette("husl", n_models))
        axes[idx].set_xticks(range(n_models))
        axes[idx].set_xticklabels(models, rotation=45, ha='right')
        axes[idx].set_ylabel('Score')
        axes[idx].set_title(metric.upper())
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                          f'{value:.3f}',
                          ha='center', va='bottom', fontsize=9)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved performance comparison to {output_path}")
    
    plt.show()


def plot_resource_efficiency(model_results: Dict[str, Dict[str, Any]],
                             output_path: str = None):
    """
    Plot resource efficiency (parameters vs performance).
    
    Args:
        model_results: Dictionary of model results
        output_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    models = list(model_results.keys())
    
    # Extract data
    trainable_params = [model_results[m].get('trainable_params', 0) / 1e6 for m in models]  # In millions
    performance = [model_results[m].get('rouge1', 0) for m in models]
    training_time = [model_results[m].get('training_time_hours', 0) for m in models]
    
    # Plot 1: Parameters vs Performance
    axes[0].scatter(trainable_params, performance, s=200, alpha=0.6, 
                   c=range(len(models)), cmap='viridis')
    
    for i, model in enumerate(models):
        axes[0].annotate(model, (trainable_params[i], performance[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    axes[0].set_xlabel('Trainable Parameters (Millions)')
    axes[0].set_ylabel('ROUGE-1 Score')
    axes[0].set_title('Parameter Efficiency')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Training Time vs Performance
    axes[1].scatter(training_time, performance, s=200, alpha=0.6,
                   c=range(len(models)), cmap='viridis')
    
    for i, model in enumerate(models):
        axes[1].annotate(model, (training_time[i], performance[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    axes[1].set_xlabel('Training Time (Hours)')
    axes[1].set_ylabel('ROUGE-1 Score')
    axes[1].set_title('Time Efficiency')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Resource Efficiency Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved resource efficiency plot to {output_path}")
    
    plt.show()


def plot_statistical_significance(comparison_results: Dict[str, Dict[str, Any]],
                                  output_path: str = None):
    """
    Plot heatmap of statistical significance (p-values).
    
    Args:
        comparison_results: Dictionary of comparison results
        output_path: Path to save figure
    """
    # Extract model pairs and p-values
    comparisons = list(comparison_results.keys())
    p_values = [result['p_value'] for result in comparison_results.values()]
    significant = [result.get('significant_bonferroni', result['significant']) 
                  for result in comparison_results.values()]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, max(6, len(comparisons) * 0.5)))
    
    # Create bar plot
    colors = ['green' if sig else 'red' for sig in significant]
    bars = ax.barh(comparisons, p_values, color=colors, alpha=0.6)
    
    # Add significance threshold line
    ax.axvline(x=0.05, color='black', linestyle='--', linewidth=2, label='α = 0.05')
    
    # Labels
    ax.set_xlabel('P-value')
    ax.set_title('Statistical Significance of Model Comparisons', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add p-value labels
    for i, (bar, p_val) in enumerate(zip(bars, p_values)):
        ax.text(p_val, bar.get_y() + bar.get_height()/2,
               f' p={p_val:.4f}',
               va='center', fontsize=9)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved statistical significance plot to {output_path}")
    
    plt.show()


def create_results_table(model_results: Dict[str, Dict[str, Any]],
                        metrics: List[str] = None,
                        output_path: str = None) -> pd.DataFrame:
    """
    Create formatted results table.
    
    Args:
        model_results: Dictionary of model results
        metrics: List of metrics to include
        output_path: Path to save CSV
        
    Returns:
        Pandas DataFrame
    """
    if metrics is None:
        # Get common metrics
        all_metrics = set()
        for results in model_results.values():
            all_metrics.update(results.keys())
        metrics = sorted(list(all_metrics))
    
    # Create DataFrame
    df = pd.DataFrame(model_results).T
    df = df[metrics] if all(m in df.columns for m in metrics) else df
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(4)
    
    if output_path:
        df.to_csv(output_path)
        print(f"Saved results table to {output_path}")
    
    return df


def plot_comprehensive_results(model_results: Dict[str, Dict[str, Any]],
                               comparison_results: Dict[str, Dict[str, Any]] = None,
                               output_dir: str = "./results/visualizations"):
    """
    Create all visualization plots.
    
    Args:
        model_results: Dictionary of model results
        comparison_results: Dictionary of statistical comparison results
        output_dir: Directory to save plots
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("Generating visualizations...")
    
    # Performance comparison
    print("  Creating performance comparison plot...")
    plot_performance_comparison(
        model_results,
        metrics=['rouge1', 'rouge2', 'bleu', 'bertscore_f1'],
        output_path=f"{output_dir}/performance_comparison.png"
    )
    
    # Resource efficiency
    print("  Creating resource efficiency plot...")
    plot_resource_efficiency(
        model_results,
        output_path=f"{output_dir}/resource_efficiency.png"
    )
    
    # Statistical significance
    if comparison_results:
        print("  Creating statistical significance plot...")
        plot_statistical_significance(
            comparison_results,
            output_path=f"{output_dir}/statistical_significance.png"
        )
    
    # Results table
    print("  Creating results table...")
    create_results_table(
        model_results,
        output_path=f"{output_dir}/results_table.csv"
    )
    
    print(f"\nAll visualizations saved to {output_dir}")
