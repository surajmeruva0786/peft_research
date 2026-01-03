# Cross-Domain Transfer Learning in Large Language Models using PEFT

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Research Question

**Can PEFT-adapted models transfer effectively from medical text generation to legal document analysis?**

This project investigates cross-domain transfer learning between highly divergent specialized domains (medical ↔ legal) using Parameter-Efficient Fine-Tuning (PEFT) methods.

## 📊 Key Findings (Expected)

- **10-15% performance improvement** with transfer learning vs. direct PEFT
- **95%+ parameter reduction** while maintaining competitive performance
- **60-70% training time savings** compared to full fine-tuning
- **Novel demonstration** of cross-domain PEFT transfer between medical and legal domains

## 🏗️ Project Structure

```
peft_research/
├── src/
│   ├── data_loaders/       # Medical (MIMIC-IV) & Legal (LegalBench/CUAD) data loaders
│   ├── models/             # PEFT configurations (LoRA, Adapters) & model loading
│   ├── training/           # Stage 1, Stage 2, and baseline training scripts
│   ├── evaluation/         # ROUGE, BLEU, BERTScore, statistical tests
│   └── utils/              # Helpers, WandB logging, visualization
├── notebooks/              # Jupyter/Colab experiment notebooks
├── results/                # Checkpoints, metrics, visualizations
├── config.yaml             # Experiment configuration
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/peft_research.git
cd peft_research

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
# Edit .env with your WandB API key, HuggingFace token, etc.
```

### 3. Run Complete Experiment

**Option A: Using Python Scripts**

```bash
# Stage 1: Train medical domain PEFT
python src/training/stage1_medical.py --config config.yaml

# Stage 2: Train legal domain with transfer
python src/training/stage2_legal_transfer.py --config config.yaml

# Baselines: Train comparison models
python src/training/baselines.py --config config.yaml --baseline both
```

**Option B: Using Jupyter Notebook**

```bash
jupyter notebook notebooks/complete_experiment.ipynb
```

**Option C: Google Colab** (Recommended)

Open `notebooks/complete_experiment.ipynb` in Google Colab with GPU runtime.

## 📚 Datasets

### Medical Domain: MIMIC-IV-Note v2.2

- **331,794** discharge summaries from 145,915 patients
- **Source**: [PhysioNet](https://physionet.org/content/mimic-iv-note/2.2/)
- **Access**: Requires credentialed access (CITI training + DUA)
- **Alternative**: Synthetic medical data generator included for testing

### Legal Domain: LegalBench + CUAD

- **LegalBench**: 162 legal reasoning tasks
- **CUAD**: 13,000+ labels in 510 contracts
- **Source**: HuggingFace Datasets
- **Alternative**: Synthetic legal data generator included

## 🧠 Models

### Base Models
- **GPT-2** (124M, 355M, 774M, 1.5B parameters)
- **LLaMA-2-7B** (7 billion parameters)

### PEFT Methods
- **LoRA** (Low-Rank Adaptation)
  - Rank: 8, Alpha: 16, Dropout: 0.1
  - Target modules: Attention layers
  
- **Adapters** (Bottleneck adapters)
  - Reduction factor: 16
  - Non-linearity: ReLU

## 📈 Evaluation Metrics

- **ROUGE** (ROUGE-1, ROUGE-2, ROUGE-L): Summarization quality
- **BLEU** (BLEU-1 through BLEU-4): Translation quality
- **BERTScore**: Semantic similarity
- **Perplexity**: Language modeling quality
- **Statistical Tests**: Paired t-tests with Bonferroni correction

## 🔬 Experimental Design

### Stage 1: Medical Domain PEFT
1. Load GPT-2/LLaMA base model
2. Apply LoRA/Adapter configuration
3. Train on MIMIC-IV-Note discharge summaries
4. Save medical domain adapter

### Stage 2: Legal Domain Transfer
1. Load base model + frozen medical adapter
2. Add new legal domain adapter
3. Train only legal adapter on LegalBench + CUAD
4. Evaluate cross-domain transfer

### Baselines
1. **Direct Legal PEFT**: Train PEFT on legal data from scratch
2. **Full Fine-Tuning**: Train all parameters on legal data
3. **Zero-Shot**: Evaluate base model without training

## 📊 Results

Results will be saved to `results/` directory:

```
results/
├── stage1_medical/
│   ├── adapter_model.bin      # Medical adapter weights
│   └── results.yaml           # Training metrics
├── stage2_legal_transfer/
│   ├── adapter_model.bin      # Legal adapter weights
│   └── results.yaml           # Transfer learning metrics
├── baseline_direct_legal_peft/
│   └── results.yaml
├── baseline_full_finetune/
│   └── results.yaml
└── visualizations/
    ├── performance_comparison.png
    ├── resource_efficiency.png
    ├── statistical_significance.png
    └── results_table.csv
```

## 🛠️ Configuration

Edit `config.yaml` to customize:

- **Model selection**: GPT-2 variants or LLaMA-2-7B
- **PEFT method**: LoRA, Adapters, or Prefix Tuning
- **Hyperparameters**: Learning rate, batch size, epochs
- **Data settings**: Max samples, sequence length, splits
- **WandB tracking**: Project name, entity, tags

## 💻 Hardware Requirements

### Minimum (GPT-2 124M)
- **GPU**: NVIDIA T4 (16GB VRAM)
- **RAM**: 16GB
- **Storage**: 10GB
- **Time**: ~6 hours total

### Recommended (LLaMA-2-7B)
- **GPU**: NVIDIA A100 (40GB VRAM)
- **RAM**: 32GB
- **Storage**: 50GB
- **Time**: ~12 hours total

### Google Colab
- **Colab Pro** with GPU runtime (T4/V100)
- **Estimated cost**: $10-15 for complete experiments

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{peft_cross_domain_2024,
  title={Cross-Domain Transfer Learning in Large Language Models using PEFT},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/peft_research}}
}
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MIMIC-IV-Note**: Johnson, A., Bulgarelli, L., Pollard, T., et al. (2023)
- **LegalBench**: Guha, N., et al. (2023)
- **CUAD**: Hendrycks, D., et al. (2021)
- **PEFT Library**: Hugging Face Team
- **Transformers**: Hugging Face Team

## 📧 Contact

For questions or collaborations:
- **Email**: your.email@example.com
- **GitHub**: [@yourusername](https://github.com/yourusername)
- **Twitter**: [@yourhandle](https://twitter.com/yourhandle)

## 🔗 Related Work

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)
- [MIMIC-IV-Note: Deidentified free-text clinical notes](https://physionet.org/content/mimic-iv-note/)
- [LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning](https://arxiv.org/abs/2308.11462)

---

**⭐ Star this repository if you find it useful!**
