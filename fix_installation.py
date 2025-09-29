#!/usr/bin/env python
"""
Script to fix common installation issues for the customer support chatbot.
"""

import os
import sys
import shutil
import argparse

def create_directories():
    """Create necessary directories."""
    print("Creating necessary directories...")
    
    directories = [
        "data/raw",
        "data/processed",
        "data/finetuned",
        "models",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_config():
    """Check if config.yaml exists."""
    print("\nChecking if config.yaml exists...")
    
    if os.path.exists("config.yaml"):
        print("✅ config.yaml exists")
    else:
        print("❌ config.yaml does not exist")
        print("   Creating a default config.yaml file...")
        
        # Check if there's a config.yaml.example file
        if os.path.exists("config.yaml.example"):
            shutil.copy("config.yaml.example", "config.yaml")
            print("✅ Created config.yaml from config.yaml.example")
        else:
            print("❌ config.yaml.example does not exist")
            print("   Please create a config.yaml file manually")

def check_package_structure():
    """Check if the package structure is correct."""
    print("\nChecking package structure...")
    
    # Check if src directory exists
    if os.path.exists("src"):
        print("✅ src directory exists")
    else:
        print("❌ src directory does not exist")
        print("   Please make sure you're in the correct directory")
        return
    
    # Check if src/__init__.py exists
    if os.path.exists("src/__init__.py"):
        print("✅ src/__init__.py exists")
    else:
        print("❌ src/__init__.py does not exist")
        print("   Creating src/__init__.py...")
        with open("src/__init__.py", "w") as f:
            f.write('"""Customer Support Chatbot package."""\n\n__version__ = "0.1.0"\n')
        print("✅ Created src/__init__.py")
    
    # Check if src/models/__init__.py exists
    if os.path.exists("src/models/__init__.py"):
        print("✅ src/models/__init__.py exists")
    else:
        print("❌ src/models/__init__.py does not exist")
        print("   Creating src/models/__init__.py...")
        with open("src/models/__init__.py", "w") as f:
            f.write('"""Model implementations for the customer support chatbot."""\n\nfrom .base_model import ChatbotModel\nfrom .peft_model import PEFTModel\nfrom .adapter_model import AdapterModel\nfrom .lora_model import LoRAModel\n\n__all__ = ["ChatbotModel", "PEFTModel", "AdapterModel", "LoRAModel"]\n')
        print("✅ Created src/models/__init__.py")

def main():
    """Main function to fix installation issues."""
    parser = argparse.ArgumentParser(description="Fix common installation issues for the customer support chatbot")
    parser.add_argument("--all", action="store_true", help="Fix all issues")
    parser.add_argument("--directories", action="store_true", help="Create necessary directories")
    parser.add_argument("--config", action="store_true", help="Check if config.yaml exists")
    parser.add_argument("--package", action="store_true", help="Check if the package structure is correct")
    args = parser.parse_args()
    
    # If no arguments are provided, show help
    if not any(vars(args).values()):
        parser.print_help()
        return
    
    # Fix all issues
    if args.all:
        create_directories()
        check_config()
        check_package_structure()
        return
    
    # Fix specific issues
    if args.directories:
        create_directories()
    
    if args.config:
        check_config()
    
    if args.package:
        check_package_structure()

if __name__ == "__main__":
    main()
