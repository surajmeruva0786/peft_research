"""
Evaluation metrics for model performance.

Implements ROUGE, BLEU, BERTScore, and Perplexity metrics.
"""

import torch
import numpy as np
from typing import List, Dict, Any
from evaluate import load
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


class MetricsCalculator:
    """Calculate various evaluation metrics."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize metrics calculator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.eval_config = config.get('evaluation', {})
        
        # Load metrics
        print("Loading evaluation metrics...")
        self.rouge = load("rouge")
        self.bleu = load("bleu")
        self.bertscore = load("bertscore")
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute ROUGE scores.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of ROUGE scores
        """
        rouge_config = self.eval_config.get('rouge', {})
        
        results = self.rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=rouge_config.get('use_stemmer', True),
            rouge_types=rouge_config.get('rouge_types', ['rouge1', 'rouge2', 'rougeL'])
        )
        
        # Extract scores
        scores = {}
        for key, value in results.items():
            if isinstance(value, (int, float)):
                scores[key] = value
            elif hasattr(value, 'mid'):  # AggregateScore object
                scores[key] = value.mid.fmeasure
        
        return scores
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute BLEU scores.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of BLEU scores
        """
        bleu_config = self.eval_config.get('bleu', {})
        
        # BLEU expects references as list of lists
        references_formatted = [[ref] for ref in references]
        
        results = self.bleu.compute(
            predictions=predictions,
            references=references_formatted,
            max_order=bleu_config.get('max_order', 4)
        )
        
        return {
            'bleu': results['bleu'],
            'bleu_1': results['precisions'][0] if len(results['precisions']) > 0 else 0,
            'bleu_2': results['precisions'][1] if len(results['precisions']) > 1 else 0,
            'bleu_3': results['precisions'][2] if len(results['precisions']) > 2 else 0,
            'bleu_4': results['precisions'][3] if len(results['precisions']) > 3 else 0,
        }
    
    def compute_bertscore(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute BERTScore.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of BERTScore metrics
        """
        bertscore_config = self.eval_config.get('bertscore', {})
        
        results = self.bertscore.compute(
            predictions=predictions,
            references=references,
            model_type=bertscore_config.get('model_type', 'microsoft/deberta-base-mnli'),
            num_layers=bertscore_config.get('num_layers', None),
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        return {
            'bertscore_precision': np.mean(results['precision']),
            'bertscore_recall': np.mean(results['recall']),
            'bertscore_f1': np.mean(results['f1'])
        }
    
    def compute_all_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary of all metrics
        """
        print("Computing evaluation metrics...")
        
        all_metrics = {}
        
        # ROUGE
        print("  Computing ROUGE...")
        rouge_scores = self.compute_rouge(predictions, references)
        all_metrics.update(rouge_scores)
        
        # BLEU
        print("  Computing BLEU...")
        bleu_scores = self.compute_bleu(predictions, references)
        all_metrics.update(bleu_scores)
        
        # BERTScore
        print("  Computing BERTScore...")
        bertscore_scores = self.compute_bertscore(predictions, references)
        all_metrics.update(bertscore_scores)
        
        return all_metrics


def generate_predictions(model, tokenizer, dataset, config: Dict[str, Any], 
                        max_samples: int = None) -> List[str]:
    """
    Generate predictions from model.
    
    Args:
        model: Model to use for generation
        tokenizer: Tokenizer
        dataset: Dataset to generate from
        config: Configuration dictionary
        max_samples: Maximum number of samples to generate
        
    Returns:
        List of generated texts
    """
    gen_config = config.get('evaluation', {}).get('generation', {})
    
    # Limit samples
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    predictions = []
    device = next(model.parameters()).device
    
    print(f"Generating predictions for {len(dataset)} samples...")
    
    for item in tqdm(dataset):
        # Get input text (truncate to leave room for generation)
        input_text = item['text'][:200]  # Use first 200 chars as prompt
        
        # Tokenize
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=gen_config.get('max_new_tokens', 256),
                temperature=gen_config.get('temperature', 0.7),
                top_p=gen_config.get('top_p', 0.9),
                do_sample=gen_config.get('do_sample', True),
                num_return_sequences=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove input prompt from generated text
        generated_text = generated_text[len(input_text):].strip()
        
        predictions.append(generated_text)
    
    return predictions


def evaluate_model(model, tokenizer, test_dataset, config: Dict[str, Any],
                  max_samples: int = 500) -> Dict[str, float]:
    """
    Evaluate model on test dataset.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        test_dataset: Test dataset
        config: Configuration dictionary
        max_samples: Maximum number of samples to evaluate
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Generate predictions
    predictions = generate_predictions(model, tokenizer, test_dataset, config, max_samples)
    
    # Get references (full texts)
    if max_samples:
        test_dataset = test_dataset.select(range(min(max_samples, len(test_dataset))))
    references = test_dataset['text']
    
    # Compute metrics
    metrics_calculator = MetricsCalculator(config)
    metrics = metrics_calculator.compute_all_metrics(predictions, references)
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Results"):
    """
    Print metrics in a formatted table.
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the table
    """
    print("\n" + "="*60)
    print(title)
    print("="*60)
    
    # Group metrics by type
    rouge_metrics = {k: v for k, v in metrics.items() if 'rouge' in k.lower()}
    bleu_metrics = {k: v for k, v in metrics.items() if 'bleu' in k.lower()}
    bertscore_metrics = {k: v for k, v in metrics.items() if 'bertscore' in k.lower()}
    other_metrics = {k: v for k, v in metrics.items() 
                    if k not in rouge_metrics and k not in bleu_metrics and k not in bertscore_metrics}
    
    if rouge_metrics:
        print("\nROUGE Scores:")
        for key, value in rouge_metrics.items():
            print(f"  {key:20s}: {value:.4f}")
    
    if bleu_metrics:
        print("\nBLEU Scores:")
        for key, value in bleu_metrics.items():
            print(f"  {key:20s}: {value:.4f}")
    
    if bertscore_metrics:
        print("\nBERTScore:")
        for key, value in bertscore_metrics.items():
            print(f"  {key:20s}: {value:.4f}")
    
    if other_metrics:
        print("\nOther Metrics:")
        for key, value in other_metrics.items():
            print(f"  {key:20s}: {value:.4f}")
    
    print("="*60 + "\n")
