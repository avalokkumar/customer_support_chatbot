# Installation Guide

This guide provides detailed instructions for installing the Customer Support Chatbot.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (optional, for cloning the repository)

## Installation Options

### Option 1: Quick Installation

For a quick installation, you can use the provided setup script:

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

### Option 2: Manual Installation

#### Step 1: Clone the repository (if you haven't already)

```bash
git clone https://github.com/avalokkumar/customer_support_chatbot.git
cd customer_support_chatbot
```

#### Step 2: Create and activate a virtual environment

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

#### Step 3: Install the package

```bash
# Install in development mode (recommended)
pip install -e .
```

## Verifying the Installation

After installation, you can verify that everything is working correctly:

```bash
# Run the installation test script
python test_installation.py
```

## Running the Chatbot

Once installed, you can run the chatbot using one of the following methods:

### Using the command-line script

```bash
# If installed in development mode
chatbot

# Or directly
python app.py
```

### Using specific prompting techniques

```bash
# Using few-shot prompting
chatbot --prompt-technique few-shot

# Using zero-shot prompting
chatbot --prompt-technique zero-shot

# Using chain-of-thought prompting
chatbot --prompt-technique chain-of-thought

# Using role-specific prompting (default)
chatbot --prompt-technique role-specific
```

## Generating Sample Data

You can generate sample data for testing:

```bash
# If installed in development mode
chatbot-generate-data

# Or directly
python scripts/generate_sample_data.py
```

## Training Models

You can train models using different adaptation techniques:

```bash
# If installed in development mode
chatbot-train --model-type lora

# Or directly
python -m src.training.trainer --model-type lora
```

## Troubleshooting

If you encounter any issues during installation:

1. **ImportError**: Make sure you've activated the virtual environment and installed the package in development mode.

2. **ModuleNotFoundError**: Check that all dependencies are installed correctly.

3. **File not found errors**: Make sure you're running commands from the project root directory.

4. **Permission errors**: Make sure you have the necessary permissions to create directories and files.

5. **CUDA errors**: If you're using a GPU, ensure you have the correct CUDA version installed for your PyTorch version.
