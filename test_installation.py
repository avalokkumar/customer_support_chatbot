#!/usr/bin/env python
"""
Script to test the installation of the customer support chatbot package.
"""

import os
import sys
import importlib

def check_module(module_name):
    """Check if a module can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False

def main():
    """Main function to test the installation."""
    print("Testing customer support chatbot installation...\n")
    
    # Check if src module can be imported
    print("Checking if src module can be imported...")
    if check_module("src"):
        print("✅ src module can be imported")
    else:
        print("❌ src module cannot be imported")
    
    # Check if src.models module can be imported
    print("\nChecking if src.models module can be imported...")
    if check_module("src.models"):
        print("✅ src.models module can be imported")
    else:
        print("❌ src.models module cannot be imported")
    
    # Check if src.models.base_model module can be imported
    print("\nChecking if src.models.base_model module can be imported...")
    if check_module("src.models.base_model"):
        print("✅ src.models.base_model module can be imported")
    else:
        print("❌ src.models.base_model module cannot be imported")
    
    # Check if src.prompts module can be imported
    print("\nChecking if src.prompts module can be imported...")
    if check_module("src.prompts"):
        print("✅ src.prompts module can be imported")
    else:
        print("❌ src.prompts module cannot be imported")
    
    # Check if config.yaml exists
    print("\nChecking if config.yaml exists...")
    if os.path.exists("config.yaml"):
        print("✅ config.yaml exists")
    else:
        print("❌ config.yaml does not exist")
    
    # Check if app.py exists
    print("\nChecking if app.py exists...")
    if os.path.exists("app.py"):
        print("✅ app.py exists")
    else:
        print("❌ app.py does not exist")
    
    # Print summary
    print("\nInstallation test completed.")

if __name__ == "__main__":
    main()
