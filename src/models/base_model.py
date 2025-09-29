"""
Base model implementation for the customer support chatbot.
"""

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

class ChatbotModel:
    """
    Base class for chatbot models.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        """
        Initialize the chatbot model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        # Set model to evaluation mode by default
        self.model.eval()
        
        # Get generation parameters from config
        self.max_length = config["model"].get("max_length", 100)
        self.temperature = config["model"].get("temperature", 0.7)
        self.top_p = config["model"].get("top_p", 0.9)
        self.top_k = config["model"].get("top_k", 50)
        self.num_beams = config["model"].get("num_beams", 1)
        self.no_repeat_ngram_size = config["model"].get("no_repeat_ngram_size", 3)
        
    def generate(self, prompt: str) -> str:
        """
        Generate a response for the given prompt.
        
        Args:
            prompt: Input prompt
            
        Returns:
            str: Generated response
        """
        # Tokenize the prompt
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        
        # Move inputs to the same device as the model
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.max_length + inputs["input_ids"].shape[1],
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                num_beams=self.num_beams,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode the generated output
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        
        return response.strip()
    
    def save(self, path: str) -> None:
        """
        Save the model and tokenizer.
        
        Args:
            path: Path to save the model
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        """
        Load the model and tokenizer.
        
        Args:
            path: Path to load the model from
        """
        self.model = self.model.from_pretrained(path)
        self.tokenizer = self.tokenizer.from_pretrained(path)
        self.model.eval()
