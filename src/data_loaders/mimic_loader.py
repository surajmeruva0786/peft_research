"""
Medical domain data loader for MIMIC-IV-Note and synthetic medical data.
"""

import os
import pandas as pd
from datasets import Dataset, DatasetDict
from typing import Dict, Any, Optional
from .preprocessing import TextPreprocessor, split_dataset, print_dataset_stats


class MedicalDataLoader:
    """Load and preprocess medical domain data."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize medical data loader.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.medical_config = config.get('data', {}).get('medical', {})
        self.preprocessor = TextPreprocessor(config)
        self.use_synthetic = self.medical_config.get('use_synthetic', True)
    
    def load_mimic_iv(self, data_path: str) -> Dataset:
        """
        Load MIMIC-IV-Note discharge summaries.
        
        Args:
            data_path: Path to MIMIC-IV-Note data directory
            
        Returns:
            HuggingFace Dataset
        """
        # Load discharge summaries from CSV
        discharge_path = os.path.join(data_path, "discharge.csv")
        
        if not os.path.exists(discharge_path):
            raise FileNotFoundError(
                f"MIMIC-IV-Note discharge.csv not found at {discharge_path}. "
                "Please download from PhysioNet: https://physionet.org/content/mimic-iv-note/2.2/"
            )
        
        # Read CSV
        df = pd.read_csv(discharge_path)
        
        # Extract text column (discharge summaries)
        # MIMIC-IV-Note structure: subject_id, hadm_id, note_id, note_type, note_seq, charttime, storetime, text
        if 'text' not in df.columns:
            raise ValueError("Expected 'text' column in MIMIC-IV-Note data")
        
        # Create dataset
        dataset = Dataset.from_pandas(df[['text']])
        
        return dataset
    
    def create_synthetic_medical_data(self, num_samples: int = 1000) -> Dataset:
        """
        Create synthetic medical data for testing without MIMIC-IV access.
        
        Args:
            num_samples: Number of synthetic samples to generate
            
        Returns:
            HuggingFace Dataset
        """
        # Medical templates for synthetic data
        templates = [
            "Patient admitted with {condition}. History of {history}. Physical examination revealed {findings}. "
            "Laboratory results showed {lab_results}. Treatment plan includes {treatment}. "
            "Patient discharged in {status} condition with follow-up in {followup}.",
            
            "Chief complaint: {complaint}. Patient is a {age}-year-old {gender} with {history}. "
            "Vital signs: {vitals}. Assessment: {assessment}. Plan: {plan}. "
            "Medications: {medications}. Discharge instructions: {instructions}.",
            
            "{age}-year-old patient presented with {symptoms}. Past medical history significant for {pmh}. "
            "Diagnostic workup included {diagnostics}. Diagnosis: {diagnosis}. "
            "Initiated treatment with {treatment}. Prognosis: {prognosis}.",
        ]
        
        # Medical vocabulary
        conditions = ["acute myocardial infarction", "pneumonia", "sepsis", "heart failure", "COPD exacerbation"]
        histories = ["hypertension", "diabetes mellitus type 2", "chronic kidney disease", "atrial fibrillation"]
        findings = ["tachycardia", "decreased breath sounds", "peripheral edema", "elevated JVP"]
        lab_results = ["elevated troponin", "leukocytosis", "acute kidney injury", "metabolic acidosis"]
        treatments = ["IV antibiotics", "diuretics", "anticoagulation", "oxygen therapy", "cardiac monitoring"]
        statuses = ["stable", "improved", "good"]
        followups = ["1 week", "2 weeks", "1 month"]
        
        import random
        random.seed(42)
        
        synthetic_texts = []
        for i in range(num_samples):
            template = random.choice(templates)
            text = template.format(
                condition=random.choice(conditions),
                history=random.choice(histories),
                findings=random.choice(findings),
                lab_results=random.choice(lab_results),
                treatment=random.choice(treatments),
                status=random.choice(statuses),
                followup=random.choice(followups),
                complaint=random.choice(conditions),
                age=random.randint(40, 85),
                gender=random.choice(["male", "female"]),
                vitals=f"BP {random.randint(110, 160)}/{random.randint(60, 95)}, HR {random.randint(60, 110)}",
                assessment=random.choice(conditions),
                plan=random.choice(treatments),
                medications=random.choice(treatments),
                instructions="Rest, follow medication regimen, return if symptoms worsen",
                symptoms=random.choice(findings),
                pmh=random.choice(histories),
                diagnostics="ECG, chest X-ray, laboratory studies",
                diagnosis=random.choice(conditions),
                prognosis="favorable with adherence to treatment"
            )
            synthetic_texts.append(text)
        
        dataset = Dataset.from_dict({"text": synthetic_texts})
        return dataset
    
    def load_and_preprocess(self) -> DatasetDict:
        """
        Load and preprocess medical data.
        
        Returns:
            DatasetDict with train/val/test splits
        """
        # Load data
        if self.use_synthetic:
            print("Using synthetic medical data for testing...")
            max_samples = self.medical_config.get('max_samples', 1000)
            dataset = self.create_synthetic_medical_data(num_samples=max_samples)
        else:
            print("Loading MIMIC-IV-Note data...")
            data_path = self.medical_config.get('dataset_path')
            dataset = self.load_mimic_iv(data_path)
            
            # Limit samples if specified
            max_samples = self.medical_config.get('max_samples')
            if max_samples:
                dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        # Preprocess
        print("Preprocessing medical data...")
        dataset = self.preprocessor.preprocess_dataset(dataset)
        
        # Split dataset
        splits = split_dataset(
            dataset,
            train_ratio=self.medical_config.get('train_split', 0.7),
            val_ratio=self.medical_config.get('val_split', 0.15),
            test_ratio=self.medical_config.get('test_split', 0.15),
            seed=self.config.get('experiment', {}).get('random_seed', 42)
        )
        
        # Print statistics
        for split_name, split_data in splits.items():
            print_dataset_stats(split_data, f"Medical {split_name}")
        
        return DatasetDict(splits)


if __name__ == "__main__":
    # Test with synthetic data
    import yaml
    
    with open("../../config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    loader = MedicalDataLoader(config)
    dataset = loader.load_and_preprocess()
    
    print("\nSample medical text:")
    print(dataset['train'][0]['text'])
