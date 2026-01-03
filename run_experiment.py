"""
Complete Cross-Domain Transfer Learning Experiment

This script runs the entire research pipeline:
1. Stage 1: Train medical domain PEFT
2. Stage 2: Train legal domain with transfer
3. Baselines: Direct PEFT and full fine-tuning
4. Evaluation: Comprehensive metrics and statistical tests
5. Visualization: Generate all plots and tables

Can be run as a Python script or converted to Jupyter notebook.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import load_config, set_seed, create_output_dir, save_results
from src.training.stage1_medical import train_medical_peft
from src.training.stage2_legal_transfer import train_legal_transfer
from src.training.baselines import train_direct_legal_peft, train_full_finetune
from src.evaluation import evaluate_model, compare_models, print_comparison_results
from src.utils.visualization import plot_comprehensive_results
from src.data_loaders import LegalDataLoader


def run_complete_experiment(config_path: str = "config.yaml",
                            skip_baselines: bool = False,
                            skip_full_finetune: bool = True,
                            max_eval_samples: int = 500):
    """
    Run complete cross-domain transfer learning experiment.
    
    Args:
        config_path: Path to configuration file
        skip_baselines: Skip baseline training (use if already trained)
        skip_full_finetune: Skip full fine-tuning (very slow)
        max_eval_samples: Maximum samples for evaluation
    """
    print("\n" + "="*80)
    print(" "*20 + "CROSS-DOMAIN TRANSFER LEARNING EXPERIMENT")
    print(" "*15 + "Medical → Legal Domain with PEFT Methods")
    print("="*80 + "\n")
    
    # Load configuration
    config = load_config(config_path)
    set_seed(config.get('experiment', {}).get('random_seed', 42))
    
    # Create output directory
    output_dir = config.get('experiment', {}).get('output_dir', './results')
    create_output_dir(output_dir)
    
    # Dictionary to store all results
    all_results = {}
    all_models = {}
    all_tokenizers = {}
    
    # ========================================================================
    # STAGE 1: MEDICAL DOMAIN PEFT TRAINING
    # ========================================================================
    
    print("\n" + "🏥 "*20)
    print("STAGE 1: MEDICAL DOMAIN PEFT TRAINING")
    print("🏥 "*20 + "\n")
    
    stage1_output = os.path.join(output_dir, 'stage1_medical')
    
    if os.path.exists(os.path.join(stage1_output, 'adapter_model.bin')):
        print(f"✓ Medical adapter already exists at {stage1_output}")
        print("  Skipping Stage 1 training...")
    else:
        results_stage1, model_stage1, tokenizer_stage1 = train_medical_peft(
            config_path=config_path,
            output_dir=stage1_output
        )
        all_results['stage1_medical'] = results_stage1
    
    # ========================================================================
    # STAGE 2: LEGAL DOMAIN TRANSFER LEARNING
    # ========================================================================
    
    print("\n" + "⚖️ "*20)
    print("STAGE 2: LEGAL DOMAIN TRANSFER LEARNING")
    print("⚖️ "*20 + "\n")
    
    stage2_output = os.path.join(output_dir, 'stage2_legal_transfer')
    
    results_stage2, model_stage2, tokenizer_stage2 = train_legal_transfer(
        config_path=config_path,
        medical_checkpoint=stage1_output,
        output_dir=stage2_output
    )
    all_results['transfer_learning'] = results_stage2
    all_models['transfer_learning'] = model_stage2
    all_tokenizers['transfer_learning'] = tokenizer_stage2
    
    # ========================================================================
    # BASELINE 1: DIRECT LEGAL PEFT (NO TRANSFER)
    # ========================================================================
    
    if not skip_baselines:
        print("\n" + "📊 "*20)
        print("BASELINE 1: DIRECT LEGAL PEFT (NO TRANSFER)")
        print("📊 "*20 + "\n")
        
        baseline1_output = os.path.join(output_dir, 'baseline_direct_legal_peft')
        
        results_baseline1, model_baseline1, tokenizer_baseline1 = train_direct_legal_peft(
            config_path=config_path,
            output_dir=baseline1_output
        )
        all_results['direct_legal_peft'] = results_baseline1
        all_models['direct_legal_peft'] = model_baseline1
        all_tokenizers['direct_legal_peft'] = tokenizer_baseline1
    
    # ========================================================================
    # BASELINE 2: FULL FINE-TUNING (OPTIONAL - VERY SLOW)
    # ========================================================================
    
    if not skip_full_finetune and not skip_baselines:
        print("\n" + "🔥 "*20)
        print("BASELINE 2: FULL FINE-TUNING (ALL PARAMETERS)")
        print("🔥 "*20 + "\n")
        
        baseline2_output = os.path.join(output_dir, 'baseline_full_finetune')
        
        results_baseline2, model_baseline2, tokenizer_baseline2 = train_full_finetune(
            config_path=config_path,
            output_dir=baseline2_output
        )
        all_results['full_finetune'] = results_baseline2
        all_models['full_finetune'] = model_baseline2
        all_tokenizers['full_finetune'] = tokenizer_baseline2
    
    # ========================================================================
    # COMPREHENSIVE EVALUATION
    # ========================================================================
    
    print("\n" + "📈 "*20)
    print("COMPREHENSIVE EVALUATION ON LEGAL TEST SET")
    print("📈 "*20 + "\n")
    
    # Load legal test data
    legal_loader = LegalDataLoader(config)
    legal_data = legal_loader.load_and_preprocess()
    test_dataset = legal_data['test']
    
    print(f"Evaluating on {min(max_eval_samples, len(test_dataset))} test samples...\n")
    
    # Evaluate each model
    eval_results = {}
    
    for model_name, model in all_models.items():
        print(f"\nEvaluating {model_name}...")
        tokenizer = all_tokenizers[model_name]
        
        metrics = evaluate_model(
            model,
            tokenizer,
            test_dataset,
            config,
            max_samples=max_eval_samples
        )
        
        eval_results[model_name] = metrics
        
        # Add to all_results
        all_results[model_name].update(metrics)
        
        # Print metrics
        from src.evaluation import print_metrics
        print_metrics(metrics, f"{model_name} - Test Set Results")
    
    # ========================================================================
    # STATISTICAL SIGNIFICANCE TESTING
    # ========================================================================
    
    print("\n" + "📊 "*20)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("📊 "*20 + "\n")
    
    # Note: For proper statistical testing, we need per-sample scores
    # This is a simplified version - in production, you'd compute metrics per sample
    
    if len(all_models) >= 2:
        print("Comparing models on key metrics...")
        
        # Create comparison summary
        comparison_summary = {}
        
        model_names = list(all_models.keys())
        for i, model1 in enumerate(model_names):
            for model2 in model_names[i+1:]:
                comparison_key = f"{model1}_vs_{model2}"
                
                # Simple comparison based on aggregate metrics
                metrics_diff = {}
                for metric in ['rouge1', 'rouge2', 'bleu', 'bertscore_f1']:
                    if metric in all_results[model1] and metric in all_results[model2]:
                        diff = all_results[model1][metric] - all_results[model2][metric]
                        metrics_diff[metric] = diff
                
                comparison_summary[comparison_key] = metrics_diff
                
                print(f"\n{comparison_key}:")
                for metric, diff in metrics_diff.items():
                    direction = "↑" if diff > 0 else "↓"
                    print(f"  {metric}: {direction} {abs(diff):.4f}")
    
    # ========================================================================
    # VISUALIZATION
    # ========================================================================
    
    print("\n" + "📊 "*20)
    print("GENERATING VISUALIZATIONS")
    print("📊 "*20 + "\n")
    
    viz_output = os.path.join(output_dir, 'visualizations')
    
    plot_comprehensive_results(
        all_results,
        comparison_results=None,  # Would need per-sample scores for proper statistical tests
        output_dir=viz_output
    )
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    
    print("\n" + "="*80)
    print(" "*25 + "EXPERIMENT COMPLETE!")
    print("="*80 + "\n")
    
    print("📁 Results Summary:")
    print(f"  Output directory: {output_dir}")
    print(f"  Visualizations: {viz_output}")
    print(f"  Models trained: {len(all_results)}")
    
    print("\n🏆 Performance Summary:")
    for model_name, results in all_results.items():
        if 'rouge1' in results:
            print(f"\n  {model_name}:")
            print(f"    ROUGE-1: {results.get('rouge1', 0):.4f}")
            print(f"    BLEU: {results.get('bleu', 0):.4f}")
            print(f"    BERTScore F1: {results.get('bertscore_f1', 0):.4f}")
            print(f"    Trainable params: {results.get('trainable_params', 0):,}")
            print(f"    Training time: {results.get('training_time_hours', 0):.2f} hours")
    
    # Save final summary
    summary_path = os.path.join(output_dir, 'experiment_summary.yaml')
    save_results(all_results, summary_path)
    print(f"\n💾 Complete results saved to: {summary_path}")
    
    print("\n" + "="*80)
    print(" "*20 + "Thank you for using this research pipeline!")
    print("="*80 + "\n")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run complete cross-domain transfer learning experiment"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip baseline training"
    )
    parser.add_argument(
        "--include-full-finetune",
        action="store_true",
        help="Include full fine-tuning baseline (slow)"
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=500,
        help="Maximum samples for evaluation"
    )
    
    args = parser.parse_args()
    
    results = run_complete_experiment(
        config_path=args.config,
        skip_baselines=args.skip_baselines,
        skip_full_finetune=not args.include_full_finetune,
        max_eval_samples=args.max_eval_samples
    )
