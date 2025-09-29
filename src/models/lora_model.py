"""
LoRA (Low-Rank Adaptation) model implementation for the customer support chatbot.
"""

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from peft import get_peft_model, LoraConfig, TaskType, PeftModel

from .base_model import ChatbotModel

class LoRAModel(ChatbotModel):
    """
    LoRA model for the chatbot.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        """
        Initialize the LoRA model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        """
        super().__init__(model, tokenizer, config)
        
        # Get LoRA configuration
        lora_config = config["finetuning"]["lora"]
        
        # Apply LoRA to the model
        self.lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_config.get("r", 8),
            lora_alpha=lora_config.get("alpha", 16),
            lora_dropout=lora_config.get("dropout", 0.05),
            target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"])
        )
        
        # Convert the model to LoRA model
        self.model = get_peft_model(self.model, self.lora_config)
    
    def save(self, path: str) -> None:
        """
        Save the LoRA model and tokenizer.
        
        Args:
            path: Path to save the model
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        """
        Load the LoRA model and tokenizer.
        
        Args:
            path: Path to load the model from
        """
        self.model = PeftModel.from_pretrained(self.model, path)
        self.tokenizer = self.tokenizer.from_pretrained(path)
        self.model.eval()
