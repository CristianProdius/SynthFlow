# SynthFlow - DSPy-Powered Synthetic Data Generator

A production-ready synthetic data generation platform using DSPy framework to demonstrate systematic AI improvement over traditional prompting.

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Together.ai API key

### Setup

1. **Clone the repository**
```bash
cd SynthFlow
```

2. **Create and activate virtual environment**
```bash
# Create virtual environment
python3 -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
- Edit `.env` file with your Together.ai API key
- Keep other settings as default or adjust as needed

### Project Structure

```
SynthFlow/
├── backend/
│   ├── api/              # FastAPI endpoints
│   ├── dspy/             # DSPy signatures, modules, programs
│   │   ├── signatures/   # Task signatures
│   │   ├── modules/      # DSPy modules
│   │   ├── optimizer/    # Optimization configs
│   │   └── programs/     # Complete programs
│   ├── data/             # Datasets
│   │   ├── seed/         # Seed examples
│   │   ├── train/        # Training data
│   │   ├── dev/          # Validation data
│   │   └── outputs/      # Generated data
│   ├── evals/            # Evaluation metrics
│   ├── services/         # Core services
│   │   ├── providers/    # Together.ai client
│   │   ├── baselines/    # Non-DSPy implementations
│   │   └── tracking/     # Metrics tracking
│   └── storage/          # Data storage
├── frontend/             # Next.js dashboard
├── tests/                # Test suite
└── scripts/              # Utility scripts
```

### Running the System

```bash
# Run full comparison (baseline vs DSPy)
python backend/main.py --mode compare --examples 10

# Run only DSPy generation
python backend/main.py --mode dspy --tasks sentiment qa_simple --examples 25

# Run baseline only
python backend/main.py --mode baseline --examples 50

# View help for all options
python backend/main.py --help
```

## 📚 Documentation

See project documentation in the `docs/` folder for implementation details.

## 🛠️ Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Formatting
```bash
black backend/
flake8 backend/
```

### Type Checking
```bash
mypy backend/
```

## 📊 Features

### Implemented (Day 1) ✅
- **7 Task Types**: Sentiment, QA (Simple/Complex), Reasoning, Instruction, Conversation, Evaluation
- **Baseline Comparison**: Manual prompts vs DSPy programs
- **Cost Tracking**: Real-time Together.ai API cost monitoring
- **Validation System**: Format compliance and quality scoring
- **Export Formats**: JSON, JSONL, CSV
- **Rich CLI**: Progress tracking and beautiful reports

### Coming Soon (Days 2-7)
- **DSPy Optimization**: BootstrapFewShot for 25-30% improvement
- **Advanced Modules**: ChainOfThought, ReAct, TypedPredictor
- **FastAPI**: Internal team dashboard
- **Batch Processing**: Async generation at scale

## 🎯 Goals

- Demonstrate DSPy expertise for LLM engineering
- Show measurable improvements over baseline prompting
- Build production-ready data generation platform
- Track all costs and performance metrics

## 📝 License

MIT