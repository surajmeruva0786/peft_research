# Data Access Guide

## MIMIC-IV-Note Dataset Access

### Overview
MIMIC-IV-Note v2.2 contains 331,794 deidentified discharge summaries from 145,915 patients at Beth Israel Deaconess Medical Center.

### Requirements
To access MIMIC-IV-Note, you must:

1. **Complete CITI Training**
   - Go to [CITI Program](https://about.citiprogram.org/)
   - Complete "Data or Specimens Only Research" course
   - Download completion certificate

2. **Create PhysioNet Account**
   - Register at [PhysioNet](https://physionet.org/register/)
   - Verify your email address

3. **Sign Data Use Agreement**
   - Navigate to [MIMIC-IV-Note page](https://physionet.org/content/mimic-iv-note/2.2/)
   - Click "Request Access"
   - Upload CITI certificate
   - Sign Data Use Agreement
   - Wait for approval (usually 1-3 business days)

### Download Data

Once approved:

```bash
# Install PhysioNet downloader
pip install wfdb

# Download MIMIC-IV-Note
cd data/medical
wget -r -N -c -np --user YOUR_USERNAME --ask-password https://physionet.org/files/mimic-iv-note/2.2/
```

Or use the web interface to download manually.

### File Structure

After download, you should have:
```
data/medical/
└── mimic-iv-note-2.2/
    ├── note/
    │   ├── discharge.csv       # Discharge summaries (main file)
    │   ├── radiology.csv        # Radiology reports
    │   └── ...
    └── README.md
```

### Using Synthetic Data (Alternative)

If you don't have MIMIC-IV access, the project includes a synthetic medical data generator:

```yaml
# In config.yaml
data:
  medical:
    use_synthetic: true  # Set to true for synthetic data
    max_samples: 1000    # Number of synthetic samples
```

The synthetic data generator creates realistic-looking medical discharge summaries for testing purposes.

## Legal Datasets

### LegalBench

LegalBench is publicly available on HuggingFace:

```python
from datasets import load_dataset
dataset = load_dataset("nguha/legalbench")
```

No special access required.

### CUAD (Contract Understanding Atticus Dataset)

CUAD is also publicly available:

```python
from datasets import load_dataset
dataset = load_dataset("cuad")
```

No special access required.

### Using Synthetic Legal Data (Alternative)

The project includes synthetic legal data generation:

```yaml
# In config.yaml
data:
  legal:
    use_synthetic: true  # Automatically used if real data unavailable
```

## Data Privacy & Ethics

### Important Notes

1. **MIMIC-IV Data**:
   - Contains deidentified patient data
   - Must comply with Data Use Agreement
   - Do NOT attempt to re-identify patients
   - Do NOT share raw data publicly

2. **Legal Data**:
   - Publicly available datasets
   - Check individual licenses for usage restrictions

3. **Synthetic Data**:
   - Generated for research/testing only
   - Not suitable for production medical/legal applications
   - No real patient or legal information

### Best Practices

- Store data in `data/` directory (gitignored)
- Never commit raw data to version control
- Use environment variables for credentials
- Follow institutional IRB guidelines if applicable

## Troubleshooting

### PhysioNet Access Issues

**Problem**: Access request denied
- **Solution**: Ensure CITI certificate is valid and uploaded correctly
- **Solution**: Check that your institutional affiliation is clear

**Problem**: Download fails
- **Solution**: Use `wget` with `--continue` flag to resume
- **Solution**: Try downloading smaller batches

### Dataset Loading Issues

**Problem**: Out of memory
- **Solution**: Reduce `max_samples` in config.yaml
- **Solution**: Use streaming mode for large datasets

**Problem**: Tokenization errors
- **Solution**: Check `max_length` setting in config.yaml
- **Solution**: Verify tokenizer compatibility with model

## Contact

For MIMIC-IV access issues:
- Email: physionet-support@mit.edu
- Forum: https://physionet.org/forums/

For dataset-related questions in this project:
- Open an issue on GitHub
- Email: your.email@example.com
