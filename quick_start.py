"""
Quick start script for running the experiment with minimal configuration.
"""

import subprocess
import sys
import os


def check_dependencies():
    """Check if required packages are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        'torch',
        'transformers',
        'peft',
        'datasets',
        'evaluate',
        'wandb'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstalling dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed!")
    else:
        print("✅ All dependencies satisfied!")


def setup_environment():
    """Set up environment variables."""
    print("\nSetting up environment...")
    
    if not os.path.exists('.env'):
        print("⚠️  No .env file found. Creating from template...")
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            print("✅ Created .env file. Please edit it with your API keys.")
            print("   Required: WANDB_API_KEY (get from https://wandb.ai/)")
            return False
        else:
            print("⚠️  No .env.example found. Continuing without environment file...")
    else:
        print("✅ Environment file found!")
    
    return True


def run_quick_experiment():
    """Run a quick experiment with synthetic data."""
    print("\n" + "="*60)
    print("RUNNING QUICK EXPERIMENT (Synthetic Data)")
    print("="*60 + "\n")
    
    print("This will run a quick experiment with:")
    print("  - Synthetic medical data (1000 samples)")
    print("  - Synthetic legal data (1000 samples)")
    print("  - GPT-2 base model (124M parameters)")
    print("  - LoRA PEFT method")
    print("  - 2 epochs per stage")
    print("  - Skip full fine-tuning baseline")
    print("\nEstimated time: 30-60 minutes on GPU\n")
    
    response = input("Continue? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return
    
    # Run experiment
    print("\nStarting experiment...")
    subprocess.check_call([
        sys.executable,
        "run_experiment.py",
        "--config", "config.yaml",
        "--max-eval-samples", "100"
    ])


def main():
    """Main quick start function."""
    print("\n" + "🚀 "*20)
    print("CROSS-DOMAIN PEFT TRANSFER LEARNING - QUICK START")
    print("🚀 "*20 + "\n")
    
    # Check dependencies
    check_dependencies()
    
    # Setup environment
    env_ready = setup_environment()
    
    if not env_ready:
        print("\n⚠️  Please edit .env file with your API keys, then run this script again.")
        return
    
    # Run experiment
    run_quick_experiment()
    
    print("\n" + "✅ "*20)
    print("QUICK START COMPLETE!")
    print("✅ "*20 + "\n")
    
    print("Next steps:")
    print("  1. Check results in ./results/ directory")
    print("  2. View visualizations in ./results/visualizations/")
    print("  3. Review experiment_summary.yaml for detailed metrics")
    print("  4. Customize config.yaml for your own experiments")
    print("\nFor full documentation, see README.md")


if __name__ == "__main__":
    main()
