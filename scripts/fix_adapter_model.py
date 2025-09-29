#!/usr/bin/env python
"""
Script to fix the adapter model issue by creating a mock adapter model.
"""

import os
import sys
import argparse

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logger

# Set up logger
logger = setup_logger(__name__)

def create_mock_adapter_model():
    """
    Create a mock adapter model that uses the base model instead.
    """
    logger.info("Creating mock adapter model...")
    
    mock_adapter_model_path = "src/models/mock_adapter_model.py"
    
    with open(mock_adapter_model_path, "w") as f:
        f.write("""\"\"\"
Mock adapter model implementation for the customer support chatbot.
This is used when adapter-transformers is not available.
\"\"\"

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .base_model import ChatbotModel

class MockAdapterModel(ChatbotModel):
    \"\"\"
    Mock adapter model for the chatbot.
    This is used when adapter-transformers is not available.
    \"\"\"
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        \"\"\"
        Initialize the mock adapter model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        \"\"\"
        super().__init__(model, tokenizer, config)
        
        # Log warning
        import logging
        logging.warning(
            "Using mock adapter model because adapter-transformers is not available. "
            "Please install with 'pip install adapter-transformers' for full adapter support."
        )
    
    def save(self, path: str) -> None:
        \"\"\"
        Save the mock adapter model and tokenizer.
        
        Args:
            path: Path to save the model
        \"\"\"
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        \"\"\"
        Load the mock adapter model and tokenizer.
        
        Args:
            path: Path to load the model from
        \"\"\"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.model = AutoModelForCausalLM.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.eval()
""")
    
    logger.info(f"Created mock adapter model at {mock_adapter_model_path}")

def update_adapter_model_init():
    """
    Update the __init__.py file to import the mock adapter model.
    """
    logger.info("Updating __init__.py file...")
    
    init_path = "src/models/__init__.py"
    
    with open(init_path, "r") as f:
        content = f.read()
    
    if "MockAdapterModel" not in content:
        # Add import for mock adapter model
        if "from .adapter_model import AdapterModel" in content:
            content = content.replace(
                "from .adapter_model import AdapterModel",
                "try:\n    from .adapter_model import AdapterModel\nexcept ImportError:\n    from .mock_adapter_model import MockAdapterModel as AdapterModel"
            )
        else:
            logger.warning("Could not find 'from .adapter_model import AdapterModel' in __init__.py")
            logger.warning("Please update the file manually.")
            return
        
        with open(init_path, "w") as f:
            f.write(content)
        
        logger.info(f"Updated {init_path}")
    else:
        logger.info(f"{init_path} already updated")

def main():
    """
    Main function to fix the adapter model issue.
    """
    parser = argparse.ArgumentParser(description="Fix the adapter model issue")
    parser.add_argument("--create-mock", action="store_true", help="Create mock adapter model")
    parser.add_argument("--update-init", action="store_true", help="Update __init__.py file")
    parser.add_argument("--all", action="store_true", help="Apply all fixes")
    args = parser.parse_args()
    
    # If no arguments are provided, show help
    if not any(vars(args).values()):
        parser.print_help()
        return
    
    # Apply all fixes
    if args.all:
        create_mock_adapter_model()
        update_adapter_model_init()
        return
    
    # Apply specific fixes
    if args.create_mock:
        create_mock_adapter_model()
    
    if args.update_init:
        update_adapter_model_init()

if __name__ == "__main__":
    main()
