"""
Data preprocessing utilities.
"""

import re
from typing import List, Dict, Any
from datasets import Dataset


class TextPreprocessor:
    """Text preprocessing utilities for medical and legal domains."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize preprocessor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config.get('data', {}).get('preprocessing', {})
        self.lowercase = self.config.get('lowercase', False)
        self.remove_special_chars = self.config.get('remove_special_chars', False)
        self.min_length = self.config.get('min_length', 50)
        self.max_length = self.config.get('max_length', 1024)
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Optionally lowercase
        if self.lowercase:
            text = text.lower()
        
        # Optionally remove special characters (keep basic punctuation)
        if self.remove_special_chars:
            text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-\(\)]', '', text)
        
        return text
    
    def filter_by_length(self, text: str) -> bool:
        """
        Filter text by length.
        
        Args:
            text: Input text
            
        Returns:
            True if text passes length filter
        """
        length = len(text.split())
        return self.min_length <= length <= self.max_length
    
    def preprocess_dataset(self, dataset: Dataset, text_column: str = "text") -> Dataset:
        """
        Preprocess entire dataset.
        
        Args:
            dataset: HuggingFace dataset
            text_column: Name of text column
            
        Returns:
            Preprocessed dataset
        """
        # Clean text
        dataset = dataset.map(
            lambda x: {text_column: self.clean_text(x[text_column])},
            desc="Cleaning text"
        )
        
        # Filter by length
        dataset = dataset.filter(
            lambda x: self.filter_by_length(x[text_column]),
            desc="Filtering by length"
        )
        
        return dataset
    
    def create_prompt(self, text: str, domain: str = "medical") -> str:
        """
        Create domain-specific prompt.
        
        Args:
            text: Input text
            domain: Domain type ("medical" or "legal")
            
        Returns:
            Formatted prompt
        """
        if domain == "medical":
            return f"Medical Summary: {text}"
        elif domain == "legal":
            return f"Legal Document: {text}"
        else:
            return text


def split_dataset(dataset: Dataset, train_ratio: float = 0.7, 
                  val_ratio: float = 0.15, test_ratio: float = 0.15,
                  seed: int = 42) -> Dict[str, Dataset]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        dataset: HuggingFace dataset
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed
        
    Returns:
        Dictionary with 'train', 'val', 'test' splits
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # First split: train vs (val + test)
    train_test = dataset.train_test_split(
        test_size=(val_ratio + test_ratio),
        seed=seed
    )
    
    # Second split: val vs test
    val_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_test = train_test['test'].train_test_split(
        test_size=val_test_ratio,
        seed=seed
    )
    
    return {
        'train': train_test['train'],
        'val': val_test['train'],
        'test': val_test['test']
    }


def print_dataset_stats(dataset: Dataset, name: str = "Dataset"):
    """
    Print dataset statistics.
    
    Args:
        dataset: HuggingFace dataset
        name: Dataset name for display
    """
    print(f"\n{name} Statistics:")
    print(f"  Total samples: {len(dataset)}")
    
    if 'text' in dataset.column_names:
        texts = dataset['text']
        lengths = [len(text.split()) for text in texts]
        print(f"  Avg length: {sum(lengths) / len(lengths):.1f} words")
        print(f"  Min length: {min(lengths)} words")
        print(f"  Max length: {max(lengths)} words")
