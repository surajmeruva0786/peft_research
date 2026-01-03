"""
Training utilities and helper functions.
"""

import torch
import time
from torch.utils.data import DataLoader
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup
)
from typing import Dict, Any, Optional
from tqdm import tqdm


def create_training_arguments(config: Dict[str, Any], 
                              output_dir: str,
                              stage: str = "stage1") -> TrainingArguments:
    """
    Create training arguments from config.
    
    Args:
        config: Configuration dictionary
        output_dir: Output directory for checkpoints
        stage: Training stage ("stage1", "stage2", or "baseline")
        
    Returns:
        TrainingArguments object
    """
    # Get stage-specific config
    if stage == "stage1":
        train_config = config.get('training_stage1', {})
    elif stage == "stage2":
        train_config = config.get('training_stage2', {})
    else:
        train_config = config.get('baseline_training', {}).get('direct_peft', {})
    
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_config.get('num_epochs', 3),
        per_device_train_batch_size=train_config.get('batch_size', 8),
        per_device_eval_batch_size=train_config.get('batch_size', 8),
        gradient_accumulation_steps=train_config.get('gradient_accumulation_steps', 4),
        learning_rate=train_config.get('learning_rate', 3e-4),
        weight_decay=train_config.get('weight_decay', 0.01),
        warmup_steps=train_config.get('warmup_steps', 500),
        max_grad_norm=train_config.get('max_grad_norm', 1.0),
        
        # Optimization
        optim=train_config.get('optimizer', 'adamw_torch'),
        lr_scheduler_type=train_config.get('lr_scheduler', 'cosine'),
        
        # Mixed precision
        fp16=train_config.get('fp16', True) and torch.cuda.is_available(),
        bf16=train_config.get('bf16', False),
        
        # Checkpointing
        save_strategy="steps",
        save_steps=train_config.get('save_steps', 500),
        save_total_limit=train_config.get('save_total_limit', 3),
        
        # Evaluation
        evaluation_strategy=train_config.get('evaluation_strategy', 'steps'),
        eval_steps=train_config.get('eval_steps', 500),
        
        # Logging
        logging_dir=f"{output_dir}/logs",
        logging_steps=train_config.get('logging_steps', 100),
        logging_first_step=True,
        
        # Other
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["wandb"] if config.get('wandb', {}).get('enabled', False) else [],
        
        # Performance
        dataloader_num_workers=0,  # Set to 0 for Windows compatibility
        remove_unused_columns=False,
        
        # Reproducibility
        seed=config.get('experiment', {}).get('random_seed', 42),
    )


def prepare_dataset_for_training(dataset, tokenizer, max_length: int = 512):
    """
    Tokenize dataset for causal language modeling.
    
    Args:
        dataset: HuggingFace dataset
        tokenizer: Tokenizer
        max_length: Maximum sequence length
        
    Returns:
        Tokenized dataset
    """
    def tokenize_function(examples):
        # Tokenize texts
        outputs = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors=None
        )
        
        # For causal LM, labels are the same as input_ids
        outputs['labels'] = outputs['input_ids'].copy()
        
        return outputs
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )
    
    return tokenized_dataset


class ResourceMonitor:
    """Monitor training resources (time, memory, etc.)."""
    
    def __init__(self):
        self.start_time = None
        self.metrics = {}
    
    def start(self):
        """Start monitoring."""
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def stop(self) -> Dict[str, Any]:
        """
        Stop monitoring and return metrics.
        
        Returns:
            Dictionary of resource metrics
        """
        if self.start_time is None:
            return {}
        
        elapsed_time = time.time() - self.start_time
        
        metrics = {
            'training_time_seconds': elapsed_time,
            'training_time_hours': elapsed_time / 3600,
        }
        
        if torch.cuda.is_available():
            metrics['peak_memory_mb'] = torch.cuda.max_memory_allocated() / 1024**2
            metrics['peak_memory_gb'] = torch.cuda.max_memory_allocated() / 1024**3
        
        self.metrics = metrics
        return metrics
    
    def print_summary(self):
        """Print resource usage summary."""
        if not self.metrics:
            return
        
        print("\n" + "="*50)
        print("Resource Usage Summary")
        print("="*50)
        print(f"Training time: {self.metrics['training_time_hours']:.2f} hours")
        
        if 'peak_memory_gb' in self.metrics:
            print(f"Peak GPU memory: {self.metrics['peak_memory_gb']:.2f} GB")
        
        print("="*50 + "\n")


class EarlyStoppingCallback:
    """Early stopping callback for training."""
    
    def __init__(self, patience: int = 3, threshold: float = 0.01):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of evaluations to wait
            threshold: Minimum improvement threshold
        """
        self.patience = patience
        self.threshold = threshold
        self.best_metric = float('inf')
        self.counter = 0
    
    def __call__(self, eval_metric: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            eval_metric: Current evaluation metric (lower is better)
            
        Returns:
            True if training should stop
        """
        if eval_metric < self.best_metric - self.threshold:
            self.best_metric = eval_metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"\nEarly stopping triggered after {self.counter} evaluations without improvement")
                return True
            return False


def compute_perplexity(loss: float) -> float:
    """
    Compute perplexity from loss.
    
    Args:
        loss: Cross-entropy loss
        
    Returns:
        Perplexity
    """
    return torch.exp(torch.tensor(loss)).item()
