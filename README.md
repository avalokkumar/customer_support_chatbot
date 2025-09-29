# Customer Support Chatbot

A chatbot for customer support that demonstrates adaptation techniques for Large Language Models (LLMs).

## Overview

This project implements a customer support chatbot that can answer customer queries, help with troubleshooting, and provide product information. The chatbot uses state-of-the-art adaptation techniques for LLMs, including:

### Finetuning Techniques

- Parameter-efficient fine-tuning (PEFT)
- Adapters
- LoRA (Low-Rank Adaptation)

### Prompt Engineering Techniques

- Few-shot and Zero-shot prompting
- Chain-of-thought prompting
- Role-specific and user-context prompting

## Features

- Interactive chat interface
- Support for multiple product domains
- Context-aware responses
- Customizable prompts and templates
- Fine-tuning capabilities with minimal data
- Evaluation metrics for chatbot performance

## Project Structure

```bash
customer_support_chatbot/
├── src/                      # Source code
│   ├── models/               # Model implementations
│   │   ├── base_model.py     # Base model class
│   │   ├── peft_model.py     # PEFT implementation
│   │   ├── adapter_model.py  # Adapters implementation
│   │   └── lora_model.py     # LoRA implementation
│   ├── prompts/              # Prompt templates
│   │   ├── few_shot.py       # Few-shot prompting
│   │   ├── zero_shot.py      # Zero-shot prompting
│   │   ├── chain_of_thought.py # Chain-of-thought prompting
│   │   └── role_specific.py  # Role-specific prompting
│   ├── data/                 # Data handling
│   │   ├── dataset.py        # Dataset class
│   │   └── preprocessing.py  # Data preprocessing
│   ├── training/             # Training utilities
│   │   ├── trainer.py        # Trainer class
│   │   └── evaluation.py     # Evaluation metrics
│   └── utils/                # Utility functions
│       ├── config.py         # Configuration
│       └── logger.py         # Logging
├── data/                     # Data directory
│   ├── raw/                  # Raw data
│   ├── processed/            # Processed data
│   └── finetuned/            # Fine-tuned model data
├── models/                   # Saved models
├── notebooks/                # Jupyter notebooks
│   ├── data_exploration.ipynb # Data exploration
│   ├── finetuning_demo.ipynb # Fine-tuning demonstration
│   └── prompt_engineering.ipynb # Prompt engineering examples
├── docs/                     # Documentation
│   ├── setup.md              # Setup instructions
│   ├── usage.md              # Usage guide
│   ├── finetuning.md         # Fine-tuning guide
│   └── prompting.md          # Prompting guide
├── tests/                    # Tests
│   ├── test_models.py        # Model tests
│   ├── test_prompts.py       # Prompt tests
│   └── test_training.py      # Training tests
├── app.py                    # Main application
├── config.yaml               # Configuration file
├── requirements.txt          # Dependencies
└── setup.py                  # Setup script
```

## Installation

```bash
# Clone the repository
git clone https://github.com/avalokkumar/customer_support_chatbot.git
cd customer_support_chatbot

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Option 1: Install dependencies only
pip install -r requirements.txt

# Option 2: Install the package in development mode (recommended)
pip install -e .
```

### Installing in Development Mode

Installing the package in development mode (`pip install -e .`) offers several advantages:

1. Any changes you make to the code will be immediately available without reinstalling
2. The package will be available as a python3 module, so you can import it in your code
3. Command-line scripts will be installed and available in your PATH

After installing in development mode, you can use the following commands:

```bash
# Run the chatbot
chatbot

# Generate sample data
chatbot-generate-data

# Train a model
chatbot-train
```

## Quick Start

The easiest way to get started is to use the setup script:

```bash
# Make the script executable
chmod +x setup_and_run.sh

# Run the setup script
./setup_and_run.sh
```

This will:

1. Create a virtual environment
2. Install the package in development mode
3. Generate sample data
4. Run the chatbot

### Fixing Installation Issues

If you encounter any issues during installation, you can use the provided fix_installation.py script:

```bash
# Make the script executable
chmod +x fix_installation.py

# Fix all installation issues
python fix_installation.py --all

# Or fix specific issues
python fix_installation.py --directories  # Create necessary directories
python fix_installation.py --config       # Check if config.yaml exists
python fix_installation.py --package      # Check if the package structure is correct
```

### Verifying Your Installation

To verify that your installation is working correctly, you can use the provided verify_installation.sh script:

```bash
# Make the script executable
chmod +x verify_installation.sh

# Run the verification script
./verify_installation.sh
```

This script will check that:

1. Python is installed
2. The virtual environment exists
3. The package is installed correctly
4. The necessary directories exist
5. The configuration file exists
6. The application file exists
7. The package can be imported

### Fixing Installation Issues and Running Tests

If you encounter issues with the adapter model or want to run the tests, you can use the provided fix_and_test.sh script:

```bash
# Make the script executable
chmod +x fix_and_test.sh

# Run the fix and test script
./fix_and_test.sh
```

This script will:

1. Create a virtual environment if it doesn't exist
2. Install the package in development mode
3. Fix adapter model issues by creating a mock adapter model
4. Run the tests

### Troubleshooting

If you encounter any issues, please refer to the [Troubleshooting Guide](docs/troubleshooting.md) for solutions to common problems.

## Usage

```bash
# Run the chatbot application
python3 app.py

# Run with a specific prompting technique
python3 app.py --prompt-technique chain-of-thought

# Run with a custom configuration file
python3 app.py --config my_config.yaml
```

## Fine-tuning

The chatbot can be fine-tuned on custom data:

```bash
# Run fine-tuning
python3 -m src.training.trainer --config config.yaml
```

See [Fine-tuning Guide](docs/finetuning.md) for more details.

## Prompt Engineering

The chatbot supports various prompting techniques:

```bash
# Run with specific prompting technique
python3 app.py --prompt-technique chain-of-thought
```

See [Prompting Guide](docs/prompting.md) for more details.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
