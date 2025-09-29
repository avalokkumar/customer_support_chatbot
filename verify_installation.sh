#!/bin/bash
# Script to verify the installation of the customer support chatbot

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8 or higher."
    exit 1
else
    echo "✅ Python is installed."
fi

# Check if the virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run setup_and_run.sh first."
    exit 1
else
    echo "✅ Virtual environment exists."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if the package is installed
if python -c "import src" 2>/dev/null; then
    echo "✅ Package is installed."
else
    echo "❌ Package is not installed. Please run 'pip install -e .' first."
    deactivate
    exit 1
fi

# Check if the config.yaml file exists
if [ -f "config.yaml" ]; then
    echo "✅ config.yaml exists."
else
    echo "❌ config.yaml does not exist. Please create it first."
    deactivate
    exit 1
fi

# Check if the necessary directories exist
for dir in "data/raw" "data/processed" "data/finetuned" "models" "logs"; do
    if [ -d "$dir" ]; then
        echo "✅ Directory $dir exists."
    else
        echo "❌ Directory $dir does not exist. Please run fix_installation.py --directories first."
        deactivate
        exit 1
    fi
done

# Check if the app.py file exists
if [ -f "app.py" ]; then
    echo "✅ app.py exists."
else
    echo "❌ app.py does not exist. Please check your installation."
    deactivate
    exit 1
fi

# Try to run the test_installation.py script
echo "Running test_installation.py..."
python test_installation.py

# Check the exit code
if [ $? -eq 0 ]; then
    echo "✅ Installation verification completed successfully."
else
    echo "❌ Installation verification failed. Please check the errors above."
    deactivate
    exit 1
fi

# Deactivate virtual environment
deactivate

echo "All checks passed! Your installation is working correctly."
