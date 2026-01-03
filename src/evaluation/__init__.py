"""Evaluation package."""

from .metrics import (
    MetricsCalculator,
    generate_predictions,
    evaluate_model,
    print_metrics
)
from .statistical_tests import (
    paired_t_test,
    bonferroni_correction,
    compare_models,
    interpret_effect_size,
    print_comparison_results,
    create_comparison_summary
)

__all__ = [
    'MetricsCalculator',
    'generate_predictions',
    'evaluate_model',
    'print_metrics',
    'paired_t_test',
    'bonferroni_correction',
    'compare_models',
    'interpret_effect_size',
    'print_comparison_results',
    'create_comparison_summary'
]
