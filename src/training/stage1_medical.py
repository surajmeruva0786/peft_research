"""
Stage 1: Medical Domain PEFT Training

This script trains a PEFT adapter on medical domain data (MIMIC-IV-Note or synthetic).
"""

import os
import sys
import torch
from transformers import Trainer, DataCollatorForLanguageModeling
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import load_config, set_seed, create_output_dir, WandBLogger
from src.models import ModelLoader, get_model_info
from src.data_loaders import MedicalDataLoader
from src.training.trainer_utils import (
    create_training_arguments,
    prepare_dataset_for_training,
    ResourceMonitor,
    compute_perplexity
)


def train_medical_peft(config_path: str = "config.yaml", output_dir: str = None):
    """
    Train PEFT model on medical domain data.
    
    Args:
        config_path: Path to configuration file
        output_dir: Output directory for checkpoints
    """
    # Load configuration
    print("Loading configuration...")
    config = load_config(config_path)
    
    # Set random seed
    set_seed(config.get('experiment', {}).get('random_seed', 42))
    
    # Create output directory
    if output_dir is None:
        output_dir = os.path.join(
            config.get('experiment', {}).get('output_dir', './results'),
            'stage1_medical'
        )
    create_output_dir(output_dir)
    
    # Initialize WandB
    wandb_logger = WandBLogger(config)
    if wandb_logger.enabled:
        wandb_logger.run.name = f"stage1_medical_{config.get('peft', {}).get('method', 'lora')}"
    
    # Initialize resource monitor
    monitor = ResourceMonitor()
    monitor.start()
    
    print("\n" + "="*60)
    print("STAGE 1: MEDICAL DOMAIN PEFT TRAINING")
    print("="*60)
    
    # Load medical data
    print("\n[1/5] Loading medical domain data...")
    medical_loader = MedicalDataLoader(config)
    medical_data = medical_loader.load_and_preprocess()
    
    # Load model and tokenizer
    print("\n[2/5] Loading base model and creating PEFT model...")
    model_loader = ModelLoader(config)
    base_model, tokenizer = model_loader.load_base_model()
    peft_model = model_loader.create_peft_model(base_model, adapter_name="medical")
    
    # Print model info
    model_info = get_model_info(peft_model)
    print(f"\nModel Information:")
    print(f"  Total parameters: {model_info['total_params']:,}")
    print(f"  Trainable parameters: {model_info['trainable_params']:,}")
    print(f"  Trainable %: {model_info['trainable_percent']:.4f}%")
    print(f"  Model size: {model_info['size_mb']:.2f} MB")
    
    # Log model info to WandB
    if wandb_logger.enabled:
        wandb_logger.log(model_info)
    
    # Prepare datasets
    print("\n[3/5] Tokenizing datasets...")
    max_length = config.get('data', {}).get('medical', {}).get('max_length', 512)
    
    train_dataset = prepare_dataset_for_training(
        medical_data['train'], 
        tokenizer, 
        max_length=max_length
    )
    eval_dataset = prepare_dataset_for_training(
        medical_data['val'], 
        tokenizer, 
        max_length=max_length
    )
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples: {len(eval_dataset)}")
    
    # Create training arguments
    print("\n[4/5] Setting up training...")
    training_args = create_training_arguments(
        config,
        output_dir=output_dir,
        stage="stage1"
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )
    
    # Create trainer
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\n[5/5] Training medical domain PEFT adapter...")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Gradient accumulation steps: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    
    train_result = trainer.train()
    
    # Save model
    print("\nSaving medical domain adapter...")
    model_loader.save_peft_model(peft_model, output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Evaluate
    print("\nEvaluating on validation set...")
    eval_results = trainer.evaluate()
    
    # Compute perplexity
    eval_results['perplexity'] = compute_perplexity(eval_results['eval_loss'])
    
    print(f"\nValidation Results:")
    print(f"  Loss: {eval_results['eval_loss']:.4f}")
    print(f"  Perplexity: {eval_results['perplexity']:.2f}")
    
    # Stop resource monitoring
    resource_metrics = monitor.stop()
    monitor.print_summary()
    
    # Combine all results
    final_results = {
        **model_info,
        **eval_results,
        **resource_metrics,
        'stage': 'stage1_medical',
        'peft_method': config.get('peft', {}).get('method', 'lora'),
        'base_model': config.get('model', {}).get('base_model', 'gpt2')
    }
    
    # Log to WandB
    if wandb_logger.enabled:
        wandb_logger.log_summary(final_results)
        wandb_logger.finish()
    
    # Save results
    from src.utils import save_results
    save_results(final_results, os.path.join(output_dir, 'results.yaml'))
    
    print("\n" + "="*60)
    print("STAGE 1 TRAINING COMPLETE!")
    print("="*60)
    print(f"Model saved to: {output_dir}")
    print(f"Results saved to: {os.path.join(output_dir, 'results.yaml')}")
    
    return final_results, peft_model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train medical domain PEFT adapter")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    
    args = parser.parse_args()
    
    train_medical_peft(args.config, args.output_dir)
