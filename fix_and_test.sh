#!/bin/bash
# Script to fix installation issues and run tests

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8 or higher."
    exit 1
else
    echo "✅ Python is installed."
fi

# Check if the virtual environment exists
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

# Fix adapter model issues
echo "Fixing adapter model issues..."
python scripts/fix_adapter_model.py --all

# Run tests
echo "Running tests..."
python run_tests.py

# Store exit code
EXIT_CODE=$?

# Deactivate virtual environment
deactivate

# Exit with the test exit code
exit $EXIT_CODE
