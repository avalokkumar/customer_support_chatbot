#!/bin/bash
# Script to set up and run the customer support chatbot

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "Python is not installed. Please install Python 3.8 or higher."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install the package in development mode
echo "Installing the package in development mode..."
pip install -e .

# Set up the project
echo "Setting up the project..."
python scripts/setup_and_run.py --setup

# Run the chatbot
echo "Running the chatbot..."
python scripts/setup_and_run.py --run

# Deactivate virtual environment
deactivate
