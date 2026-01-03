"""
Baseline Models Training

Train baseline models for comparison:
1. Direct Legal PEFT (no transfer)
2. Full Fine-tuning on Legal data
3. Zero-shot evaluation
"""

import os
import sys
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import load_config, set_seed, create_output_dir, WandBLogger
from src.models import ModelLoader, get_model_info
from src.data_loaders import LegalDataLoader
from src.training.trainer_utils import (
    create_training_arguments,
    prepare_dataset_for_training,
    ResourceMonitor,
    compute_perplexity
)


def train_direct_legal_peft(config_path: str = "config.yaml", output_dir: str = None):
    """
    Train PEFT directly on legal data (no transfer from medical).
    
    Args:
        config_path: Path to configuration file
        output_dir: Output directory
    """
    print("\n" + "="*60)
    print("BASELINE: DIRECT LEGAL PEFT (NO TRANSFER)")
    print("="*60)
    
    # Load configuration
    config = load_config(config_path)
    set_seed(config.get('experiment', {}).get('random_seed', 42))
    
    # Create output directory
    if output_dir is None:
        output_dir = os.path.join(
            config.get('experiment', {}).get('output_dir', './results'),
            'baseline_direct_legal_peft'
        )
    create_output_dir(output_dir)
    
    # Initialize WandB
    wandb_logger = WandBLogger(config)
    if wandb_logger.enabled:
        wandb_logger.run.name = f"baseline_direct_legal_{config.get('peft', {}).get('method', 'lora')}"
    
    # Resource monitor
    monitor = ResourceMonitor()
    monitor.start()
    
    # Load legal data
    print("\n[1/5] Loading legal domain data...")
    legal_loader = LegalDataLoader(config)
    legal_data = legal_loader.load_and_preprocess()
    
    # Load model
    print("\n[2/5] Loading base model and creating PEFT model...")
    model_loader = ModelLoader(config)
    base_model, tokenizer = model_loader.load_base_model()
    peft_model = model_loader.create_peft_model(base_model, adapter_name="legal")
    
    # Model info
    model_info = get_model_info(peft_model)
    print(f"\nModel Information:")
    print(f"  Trainable parameters: {model_info['trainable_params']:,}")
    print(f"  Trainable %: {model_info['trainable_percent']:.4f}%")
    
    # Prepare datasets
    print("\n[3/5] Tokenizing datasets...")
    max_length = config.get('data', {}).get('legal', {}).get('max_length', 512)
    
    train_dataset = prepare_dataset_for_training(legal_data['train'], tokenizer, max_length)
    eval_dataset = prepare_dataset_for_training(legal_data['val'], tokenizer, max_length)
    
    # Training arguments
    print("\n[4/5] Setting up training...")
    training_args = create_training_arguments(config, output_dir, stage="baseline")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    # Trainer
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\n[5/5] Training direct legal PEFT...")
    train_result = trainer.train()
    
    # Save
    model_loader.save_peft_model(peft_model, output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Evaluate
    eval_results = trainer.evaluate()
    eval_results['perplexity'] = compute_perplexity(eval_results['eval_loss'])
    
    print(f"\nValidation Results:")
    print(f"  Loss: {eval_results['eval_loss']:.4f}")
    print(f"  Perplexity: {eval_results['perplexity']:.2f}")
    
    # Resource metrics
    resource_metrics = monitor.stop()
    monitor.print_summary()
    
    # Final results
    final_results = {
        **model_info,
        **eval_results,
        **resource_metrics,
        'baseline_type': 'direct_legal_peft',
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
    print("BASELINE DIRECT LEGAL PEFT COMPLETE!")
    print("="*60)
    
    return final_results, peft_model, tokenizer


def train_full_finetune(config_path: str = "config.yaml", output_dir: str = None):
    """
    Full fine-tuning on legal data (all parameters trainable).
    
    Args:
        config_path: Path to configuration file
        output_dir: Output directory
    """
    print("\n" + "="*60)
    print("BASELINE: FULL FINE-TUNING")
    print("="*60)
    
    # Load configuration
    config = load_config(config_path)
    set_seed(config.get('experiment', {}).get('random_seed', 42))
    
    # Create output directory
    if output_dir is None:
        output_dir = os.path.join(
            config.get('experiment', {}).get('output_dir', './results'),
            'baseline_full_finetune'
        )
    create_output_dir(output_dir)
    
    # Initialize WandB
    wandb_logger = WandBLogger(config)
    if wandb_logger.enabled:
        wandb_logger.run.name = "baseline_full_finetune"
    
    # Resource monitor
    monitor = ResourceMonitor()
    monitor.start()
    
    # Load legal data
    print("\n[1/5] Loading legal domain data...")
    legal_loader = LegalDataLoader(config)
    legal_data = legal_loader.load_and_preprocess()
    
    # Load model (no PEFT, full model)
    print("\n[2/5] Loading base model for full fine-tuning...")
    model_loader = ModelLoader(config)
    model, tokenizer = model_loader.load_base_model()
    
    # All parameters are trainable
    for param in model.parameters():
        param.requires_grad = True
    
    # Model info
    model_info = get_model_info(model)
    print(f"\nModel Information:")
    print(f"  Total parameters: {model_info['total_params']:,}")
    print(f"  All parameters trainable (100%)")
    
    # Prepare datasets
    print("\n[3/5] Tokenizing datasets...")
    max_length = config.get('data', {}).get('legal', {}).get('max_length', 512)
    
    train_dataset = prepare_dataset_for_training(legal_data['train'], tokenizer, max_length)
    eval_dataset = prepare_dataset_for_training(legal_data['val'], tokenizer, max_length)
    
    # Training arguments (adjusted for full fine-tuning)
    print("\n[4/5] Setting up training...")
    full_ft_config = config.get('baseline_training', {}).get('full_finetune', {})
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=full_ft_config.get('num_epochs', 2),
        per_device_train_batch_size=full_ft_config.get('batch_size', 4),
        per_device_eval_batch_size=full_ft_config.get('batch_size', 4),
        gradient_accumulation_steps=full_ft_config.get('gradient_accumulation_steps', 8),
        learning_rate=full_ft_config.get('learning_rate', 5e-5),
        weight_decay=0.01,
        warmup_steps=300,
        logging_steps=100,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to=["wandb"] if wandb_logger.enabled else [],
        load_best_model_at_end=True,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\n[5/5] Training with full fine-tuning...")
    print("  WARNING: This will take significantly longer than PEFT methods")
    train_result = trainer.train()
    
    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Evaluate
    eval_results = trainer.evaluate()
    eval_results['perplexity'] = compute_perplexity(eval_results['eval_loss'])
    
    print(f"\nValidation Results:")
    print(f"  Loss: {eval_results['eval_loss']:.4f}")
    print(f"  Perplexity: {eval_results['perplexity']:.2f}")
    
    # Resource metrics
    resource_metrics = monitor.stop()
    monitor.print_summary()
    
    # Final results
    final_results = {
        **model_info,
        **eval_results,
        **resource_metrics,
        'baseline_type': 'full_finetune',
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
    print("BASELINE FULL FINE-TUNING COMPLETE!")
    print("="*60)
    
    return final_results, model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train baseline models")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--baseline", type=str, choices=['direct_peft', 'full_finetune', 'both'],
                       default='both', help="Which baseline to train")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    
    args = parser.parse_args()
    
    if args.baseline in ['direct_peft', 'both']:
        print("\n\nTraining Direct Legal PEFT baseline...")
        train_direct_legal_peft(args.config, args.output_dir)
    
    if args.baseline in ['full_finetune', 'both']:
        print("\n\nTraining Full Fine-tuning baseline...")
        train_full_finetune(args.config, args.output_dir)
