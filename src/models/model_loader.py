"""
Model loading and initialization utilities.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import get_peft_model, PeftModel
from typing import Dict, Any, Tuple, Optional
from .peft_config import get_peft_config, print_peft_parameters


class ModelLoader:
    """Utilities for loading and configuring models."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize model loader.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model_config = config.get('model', {})
        self.device = self._get_device()
    
    def _get_device(self) -> str:
        """Get device for model."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """
        Get quantization configuration for QLoRA.
        
        Returns:
            BitsAndBytesConfig or None
        """
        if not self.model_config.get('use_quantization', False):
            return None
        
        bits = self.model_config.get('quantization_bits', 4)
        
        return BitsAndBytesConfig(
            load_in_4bit=(bits == 4),
            load_in_8bit=(bits == 8),
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    
    def load_base_model(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Load base model and tokenizer.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        model_name = self.model_config.get('base_model', 'gpt2')
        
        print(f"Loading base model: {model_name}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Set pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Get quantization config
        quantization_config = self._get_quantization_config()
        
        # Determine dtype
        torch_dtype = self.model_config.get('torch_dtype', 'float16')
        if torch_dtype == 'float16':
            dtype = torch.float16
        elif torch_dtype == 'bfloat16':
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            torch_dtype=dtype,
            device_map=self.model_config.get('device_map', 'auto'),
            trust_remote_code=True
        )
        
        # Enable gradient checkpointing for memory efficiency
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
        
        print(f"Model loaded on device: {model.device}")
        
        return model, tokenizer
    
    def create_peft_model(self, base_model: AutoModelForCausalLM, 
                         adapter_name: str = "default") -> PeftModel:
        """
        Create PEFT model from base model.
        
        Args:
            base_model: Base model
            adapter_name: Name for the adapter
            
        Returns:
            PEFT model
        """
        # Get model type for target module selection
        model_type = self.model_config.get('base_model', 'gpt2')
        
        # Get PEFT configuration
        peft_config = get_peft_config(self.config, model_type)
        
        print(f"\nApplying PEFT method: {self.config.get('peft', {}).get('method', 'lora')}")
        
        # Create PEFT model
        peft_model = get_peft_model(base_model, peft_config)
        
        # Print parameter statistics
        param_stats = print_peft_parameters(peft_model)
        
        return peft_model
    
    def load_peft_checkpoint(self, base_model: AutoModelForCausalLM,
                            checkpoint_path: str,
                            adapter_name: str = "default") -> PeftModel:
        """
        Load PEFT model from checkpoint.
        
        Args:
            base_model: Base model
            checkpoint_path: Path to PEFT checkpoint
            adapter_name: Name for the adapter
            
        Returns:
            PEFT model with loaded weights
        """
        print(f"Loading PEFT checkpoint from: {checkpoint_path}")
        
        peft_model = PeftModel.from_pretrained(
            base_model,
            checkpoint_path,
            adapter_name=adapter_name
        )
        
        return peft_model
    
    def create_multi_adapter_model(self, base_model: AutoModelForCausalLM,
                                   medical_checkpoint: str,
                                   freeze_medical: bool = True) -> PeftModel:
        """
        Create model with multiple adapters for transfer learning.
        
        Args:
            base_model: Base model
            medical_checkpoint: Path to medical domain adapter
            freeze_medical: Whether to freeze medical adapter
            
        Returns:
            PEFT model with multiple adapters
        """
        print("Creating multi-adapter model for transfer learning...")
        
        # Load medical adapter
        peft_model = self.load_peft_checkpoint(
            base_model,
            medical_checkpoint,
            adapter_name="medical"
        )
        
        # Freeze medical adapter if specified
        if freeze_medical:
            print("Freezing medical adapter...")
            peft_model.set_adapter("medical")
            for param in peft_model.parameters():
                param.requires_grad = False
        
        # Add new legal adapter
        print("Adding legal adapter...")
        model_type = self.model_config.get('base_model', 'gpt2')
        legal_config = get_peft_config(self.config, model_type)
        peft_model.add_adapter("legal", legal_config)
        peft_model.set_adapter("legal")
        
        # Print parameter statistics
        print_peft_parameters(peft_model)
        
        return peft_model
    
    def save_peft_model(self, model: PeftModel, output_dir: str):
        """
        Save PEFT model adapter weights.
        
        Args:
            model: PEFT model
            output_dir: Output directory
        """
        print(f"Saving PEFT model to: {output_dir}")
        model.save_pretrained(output_dir)
        print("Model saved successfully")


def get_model_info(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Get model information.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with model info
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / 1024**2
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'trainable_percent': 100 * trainable_params / total_params if total_params > 0 else 0,
        'size_mb': size_mb,
        'device': str(next(model.parameters()).device)
    }
