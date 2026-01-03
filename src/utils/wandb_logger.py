"""
WandB logging utilities for experiment tracking.
"""

import wandb
from typing import Dict, Any, Optional
import torch


class WandBLogger:
    """Wrapper for Weights & Biases logging."""
    
    def __init__(self, config: Dict[str, Any], enabled: bool = True):
        """
        Initialize WandB logger.
        
        Args:
            config: Configuration dictionary
            enabled: Whether to enable WandB logging
        """
        self.enabled = enabled and config.get('wandb', {}).get('enabled', False)
        self.config = config
        
        if self.enabled:
            wandb_config = config.get('wandb', {})
            self.run = wandb.init(
                project=wandb_config.get('project', 'cross_domain_peft'),
                entity=wandb_config.get('entity'),
                name=wandb_config.get('run_name'),
                tags=wandb_config.get('tags', []),
                notes=wandb_config.get('notes', ''),
                config=config
            )
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log metrics to WandB.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number
        """
        if self.enabled:
            wandb.log(metrics, step=step)
    
    def log_model(self, model_path: str, name: str, metadata: Optional[Dict] = None):
        """
        Log model artifact to WandB.
        
        Args:
            model_path: Path to model checkpoint
            name: Name for the artifact
            metadata: Optional metadata dictionary
        """
        if self.enabled:
            artifact = wandb.Artifact(name, type='model', metadata=metadata or {})
            artifact.add_file(model_path)
            wandb.log_artifact(artifact)
    
    def watch_model(self, model: torch.nn.Module, log_freq: int = 100):
        """
        Watch model gradients and parameters.
        
        Args:
            model: PyTorch model to watch
            log_freq: Logging frequency
        """
        if self.enabled and self.config.get('wandb', {}).get('log_gradients', False):
            wandb.watch(model, log='all', log_freq=log_freq)
    
    def finish(self):
        """Finish WandB run."""
        if self.enabled:
            wandb.finish()
    
    def log_table(self, name: str, data: list, columns: list):
        """
        Log table to WandB.
        
        Args:
            name: Table name
            data: List of rows
            columns: Column names
        """
        if self.enabled:
            table = wandb.Table(data=data, columns=columns)
            wandb.log({name: table})
    
    def log_summary(self, summary: Dict[str, Any]):
        """
        Log summary metrics.
        
        Args:
            summary: Dictionary of summary metrics
        """
        if self.enabled:
            for key, value in summary.items():
                wandb.run.summary[key] = value
