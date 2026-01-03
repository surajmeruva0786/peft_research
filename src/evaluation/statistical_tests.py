"""
Statistical significance testing for comparing models.
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Any


def paired_t_test(scores1: List[float], scores2: List[float], 
                 alpha: float = 0.05) -> Dict[str, Any]:
    """
    Perform paired t-test between two sets of scores.
    
    Args:
        scores1: First set of scores
        scores2: Second set of scores
        alpha: Significance level
        
    Returns:
        Dictionary with test results
    """
    # Ensure same length
    assert len(scores1) == len(scores2), "Score lists must have same length"
    
    # Perform paired t-test
    t_statistic, p_value = stats.ttest_rel(scores1, scores2)
    
    # Calculate effect size (Cohen's d)
    differences = np.array(scores1) - np.array(scores2)
    cohen_d = np.mean(differences) / np.std(differences, ddof=1)
    
    # Calculate confidence interval
    mean_diff = np.mean(differences)
    std_err = stats.sem(differences)
    ci = stats.t.interval(1 - alpha, len(differences) - 1, mean_diff, std_err)
    
    return {
        't_statistic': t_statistic,
        'p_value': p_value,
        'significant': p_value < alpha,
        'cohen_d': cohen_d,
        'mean_difference': mean_diff,
        'confidence_interval_95': ci,
        'alpha': alpha
    }


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Apply Bonferroni correction for multiple comparisons.
    
    Args:
        p_values: List of p-values
        alpha: Significance level
        
    Returns:
        List of booleans indicating significance after correction
    """
    corrected_alpha = alpha / len(p_values)
    return [p < corrected_alpha for p in p_values]


def compare_models(model_results: Dict[str, Dict[str, List[float]]], 
                  metric_name: str = 'rouge1',
                  alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """
    Compare multiple models using paired t-tests.
    
    Args:
        model_results: Dictionary mapping model names to their results
                      Each result should have lists of per-sample scores
        metric_name: Name of metric to compare
        alpha: Significance level
        
    Returns:
        Dictionary of pairwise comparison results
    """
    model_names = list(model_results.keys())
    comparisons = {}
    p_values = []
    
    # Perform pairwise comparisons
    for i, model1 in enumerate(model_names):
        for model2 in model_names[i+1:]:
            scores1 = model_results[model1][metric_name]
            scores2 = model_results[model2][metric_name]
            
            comparison_key = f"{model1}_vs_{model2}"
            result = paired_t_test(scores1, scores2, alpha)
            
            comparisons[comparison_key] = result
            p_values.append(result['p_value'])
    
    # Apply Bonferroni correction
    if p_values:
        corrected_significance = bonferroni_correction(p_values, alpha)
        
        # Update significance after correction
        for i, (key, result) in enumerate(comparisons.items()):
            result['significant_bonferroni'] = corrected_significance[i]
    
    return comparisons


def interpret_effect_size(cohen_d: float) -> str:
    """
    Interpret Cohen's d effect size.
    
    Args:
        cohen_d: Cohen's d value
        
    Returns:
        Interpretation string
    """
    abs_d = abs(cohen_d)
    
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def print_comparison_results(comparisons: Dict[str, Dict[str, Any]], 
                            metric_name: str = "metric"):
    """
    Print comparison results in a formatted table.
    
    Args:
        comparisons: Dictionary of comparison results
        metric_name: Name of the metric being compared
    """
    print("\n" + "="*80)
    print(f"Statistical Comparison Results - {metric_name}")
    print("="*80)
    
    for comparison_name, result in comparisons.items():
        print(f"\n{comparison_name}:")
        print(f"  Mean difference: {result['mean_difference']:.4f}")
        print(f"  t-statistic: {result['t_statistic']:.4f}")
        print(f"  p-value: {result['p_value']:.4f}")
        print(f"  Significant (α={result['alpha']}): {result['significant']}")
        
        if 'significant_bonferroni' in result:
            print(f"  Significant (Bonferroni corrected): {result['significant_bonferroni']}")
        
        print(f"  Cohen's d: {result['cohen_d']:.4f} ({interpret_effect_size(result['cohen_d'])})")
        print(f"  95% CI: [{result['confidence_interval_95'][0]:.4f}, {result['confidence_interval_95'][1]:.4f}]")
    
    print("="*80 + "\n")


def aggregate_metrics_for_comparison(metrics_list: List[Dict[str, float]]) -> Dict[str, List[float]]:
    """
    Aggregate per-sample metrics into lists for statistical testing.
    
    Args:
        metrics_list: List of metric dictionaries (one per sample)
        
    Returns:
        Dictionary mapping metric names to lists of values
    """
    aggregated = {}
    
    # Get all metric names from first sample
    if metrics_list:
        metric_names = metrics_list[0].keys()
        
        for metric_name in metric_names:
            aggregated[metric_name] = [m[metric_name] for m in metrics_list]
    
    return aggregated


def create_comparison_summary(model_results: Dict[str, Dict[str, Any]],
                             metrics: List[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive comparison summary across multiple metrics.
    
    Args:
        model_results: Dictionary of model results
        metrics: List of metrics to compare (if None, use all)
        
    Returns:
        Summary dictionary
    """
    if metrics is None:
        # Get metrics from first model
        first_model = list(model_results.values())[0]
        metrics = list(first_model.keys())
    
    summary = {}
    
    for metric in metrics:
        # Skip if not all models have this metric
        if not all(metric in results for results in model_results.values()):
            continue
        
        # Perform comparisons for this metric
        comparisons = compare_models(model_results, metric)
        summary[metric] = comparisons
    
    return summary
