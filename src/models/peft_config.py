"""
PEFT (Parameter-Efficient Fine-Tuning) configuration utilities.
"""

from peft import LoraConfig, AdapterConfig, PrefixTuningConfig, TaskType
from typing import Dict, Any


def get_lora_config(config: Dict[str, Any], model_type: str = "gpt2") -> LoraConfig:
    """
    Get LoRA configuration.
    
    Args:
        config: Full configuration dictionary
        model_type: Model type ("gpt2" or "llama")
        
    Returns:
        LoraConfig object
    """
    lora_config = config.get('peft', {}).get('lora', {})
    
    # Set target modules based on model type
    if model_type.startswith("gpt2"):
        # GPT-2 uses c_attn for attention projections
        target_modules = lora_config.get('target_modules', ["c_attn"])
    elif "llama" in model_type.lower():
        # LLaMA uses separate q_proj, k_proj, v_proj, o_proj
        target_modules = lora_config.get('target_modules', ["q_proj", "v_proj"])
    else:
        target_modules = lora_config.get('target_modules', ["q_proj", "v_proj"])
    
    return LoraConfig(
        r=lora_config.get('r', 8),
        lora_alpha=lora_config.get('lora_alpha', 16),
        lora_dropout=lora_config.get('lora_dropout', 0.1),
        target_modules=target_modules,
        bias=lora_config.get('bias', 'none'),
        task_type=TaskType.CAUSAL_LM
    )


def get_adapter_config(config: Dict[str, Any]) -> AdapterConfig:
    """
    Get Adapter configuration.
    
    Args:
        config: Full configuration dictionary
        
    Returns:
        AdapterConfig object
    """
    adapter_config = config.get('peft', {}).get('adapter', {})
    
    return AdapterConfig(
        adapter_type=adapter_config.get('adapter_type', 'bottleneck'),
        reduction_factor=adapter_config.get('reduction_factor', 16),
        non_linearity=adapter_config.get('non_linearity', 'relu')
    )


def get_prefix_tuning_config(config: Dict[str, Any]) -> PrefixTuningConfig:
    """
    Get Prefix Tuning configuration.
    
    Args:
        config: Full configuration dictionary
        
    Returns:
        PrefixTuningConfig object
    """
    return PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=20,
        encoder_hidden_size=768  # Adjust based on model
    )


def get_peft_config(config: Dict[str, Any], model_type: str = "gpt2"):
    """
    Get PEFT configuration based on method specified in config.
    
    Args:
        config: Full configuration dictionary
        model_type: Model type for target module selection
        
    Returns:
        PEFT configuration object
    """
    method = config.get('peft', {}).get('method', 'lora').lower()
    
    if method == 'lora':
        return get_lora_config(config, model_type)
    elif method == 'adapter':
        return get_adapter_config(config)
    elif method == 'prefix_tuning':
        return get_prefix_tuning_config(config)
    else:
        raise ValueError(f"Unknown PEFT method: {method}")


def print_peft_parameters(model):
    """
    Print trainable parameters for PEFT model.
    
    Args:
        model: PEFT model
    """
    trainable_params = 0
    all_params = 0
    
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    trainable_percent = 100 * trainable_params / all_params
    
    print(f"\nPEFT Model Parameters:")
    print(f"  Trainable params: {trainable_params:,} ({trainable_percent:.2f}%)")
    print(f"  All params: {all_params:,}")
    print(f"  Trainable%: {trainable_percent:.4f}%")
    print(f"  Parameter reduction: {100 - trainable_percent:.2f}%")
    
    return {
        'trainable_params': trainable_params,
        'all_params': all_params,
        'trainable_percent': trainable_percent
    }
