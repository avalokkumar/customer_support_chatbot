"""
PEFT (Parameter-Efficient Fine-Tuning) model implementation for the customer support chatbot.
"""

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from peft import get_peft_model, LoraConfig, TaskType, PeftModel

from .base_model import ChatbotModel

class PEFTModel(ChatbotModel):
    """
    PEFT model for the chatbot using LoRA.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        """
        Initialize the PEFT model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        """
        super().__init__(model, tokenizer, config)
        
        # Get PEFT configuration
        peft_config = config["finetuning"]["peft"]
        
        # Apply PEFT to the model
        self.peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=peft_config.get("r", 8),
            lora_alpha=peft_config.get("lora_alpha", 16),
            lora_dropout=peft_config.get("lora_dropout", 0.05),
            target_modules=peft_config.get("target_modules", ["q_proj", "v_proj"])
        )
        
        # Convert the model to PEFT model
        self.model = get_peft_model(self.model, self.peft_config)
    
    def save(self, path: str) -> None:
        """
        Save the PEFT model and tokenizer.
        
        Args:
            path: Path to save the model
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        """
        Load the PEFT model and tokenizer.
        
        Args:
            path: Path to load the model from
        """
        self.model = PeftModel.from_pretrained(self.model, path)
        self.tokenizer = self.tokenizer.from_pretrained(path)
        self.model.eval()
