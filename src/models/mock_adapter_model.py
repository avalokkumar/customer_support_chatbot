"""
Mock adapter model implementation for the customer support chatbot.
This is used when adapter-transformers is not available.
"""

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .base_model import ChatbotModel

class MockAdapterModel(ChatbotModel):
    """
    Mock adapter model for the chatbot.
    This is used when adapter-transformers is not available.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        """
        Initialize the mock adapter model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        """
        super().__init__(model, tokenizer, config)
        
        # Log warning
        import logging
        logging.warning(
            "Using mock adapter model because adapter-transformers is not available. "
            "Please install with 'pip install adapter-transformers' for full adapter support."
        )
    
    def save(self, path: str) -> None:
        """
        Save the mock adapter model and tokenizer.
        
        Args:
            path: Path to save the model
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        """
        Load the mock adapter model and tokenizer.
        
        Args:
            path: Path to load the model from
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.model = AutoModelForCausalLM.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.eval()
