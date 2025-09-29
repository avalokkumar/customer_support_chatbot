# Setup Guide

This guide will help you set up the Customer Support Chatbot project on your system.

## Prerequisites

- python 3.8 or higher
- pip (python package installer)
- Virtual environment (recommended)
- GPU with CUDA support (recommended for training)

## Installation Steps

### 1. Clone the repository

```bash
git clone https://github.com/avalokkumar/customer_support_chatbot.git
cd customer_support_chatbot
```

### 2. Create and activate a virtual environment

#### On macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

#### On Windows

```bash
python3 -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Configuration

The project uses a YAML configuration file (`config.yaml`) to manage settings. You can modify this file to customize the behavior of the chatbot.

### Key Configuration Options

- **Model Settings**: Choose the model type (base, PEFT, adapter, LoRA) and pre-trained model name.
- **Fine-tuning Settings**: Configure parameters for different fine-tuning methods.
- **Prompt Settings**: Customize the prompts used by the chatbot.
- **Application Settings**: Configure the web interface settings.

## Directory Structure

Make sure the following directories exist:

```bash
mkdir -p data/raw data/processed data/finetuned
mkdir -p models logs
```

## Generate Sample Data

To generate sample data for testing:

```bash
python3 scripts/generate_sample_data.py --n-samples 100 --process
```

This will create sample conversation and preference data in the `data/raw` directory and process it into training, validation, and test sets in the `data/processed` directory.

## Next Steps

After completing the setup, you can:

1. [Train the chatbot](finetuning.md) using different adaptation techniques
2. [Use prompt engineering](prompting.md) to improve the chatbot's responses
3. [Run the chatbot application](usage.md) to interact with it

## Troubleshooting

If you encounter any issues during setup:

- **Missing dependencies**: Make sure you have installed all required packages with `pip install -r requirements.txt`
- **CUDA errors**: If you're using a GPU, ensure you have the correct CUDA version installed for your PyTorch version
- **Import errors**: Make sure you're running commands from the project root directory
- **Memory issues**: If you encounter memory issues during model loading or training, try using a smaller model or reducing batch size
