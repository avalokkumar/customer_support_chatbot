"""
Adapter model implementation for the customer support chatbot.
"""

from typing import Dict, Any, List, Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

# Import adapter-related classes conditionally to handle missing dependencies
try:
    from transformers.adapters import AutoAdapterModel
    ADAPTERS_AVAILABLE = True
except ImportError:
    try:
        from adapter_transformers import AutoAdapterModel
        ADAPTERS_AVAILABLE = True
    except ImportError:
        ADAPTERS_AVAILABLE = False

from .base_model import ChatbotModel

class AdapterModel(ChatbotModel):
    """
    Adapter model for the chatbot.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, config: Dict[str, Any]):
        """
        Initialize the adapter model.
        
        Args:
            model: Pre-trained language model
            tokenizer: Tokenizer for the model
            config: Configuration dictionary
        """
        super().__init__(model, tokenizer, config)
        
        # Get adapter configuration
        adapter_config = config["finetuning"]["adapter"]
        
        # Check if adapters are available
        if not ADAPTERS_AVAILABLE:
            raise ImportError(
                "Adapter support requires either 'adapter-transformers' or the adapters module in 'transformers'. "
                "Please install with 'pip install adapter-transformers' or upgrade to a newer version of transformers."
            )
            
        # Convert to adapter model if needed
        if not hasattr(self.model, "add_adapter"):
            self.model = AutoAdapterModel.from_pretrained(
                config["model"]["name"],
                trust_remote_code=True
            )
        
        # Add adapter
        self.model.add_adapter(
            "customer_support",
            config="pfeiffer",
            reduction_factor=adapter_config.get("adapter_size", 16),
            non_linearity="gelu"
        )
        
        # Activate the adapter
        self.model.set_active_adapters("customer_support")
        
    def save(self, path: str) -> None:
        """
        Save the adapter model and tokenizer.
        
        Args:
            path: Path to save the model
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        self.model.save_adapter(f"{path}/adapter", "customer_support")
    
    def load(self, path: str) -> None:
        """
        Load the adapter model and tokenizer.
        
        Args:
            path: Path to load the model from
        """
        if not ADAPTERS_AVAILABLE:
            raise ImportError(
                "Adapter support requires either 'adapter-transformers' or the adapters module in 'transformers'. "
                "Please install with 'pip install adapter-transformers' or upgrade to a newer version of transformers."
            )
            
        self.model = AutoAdapterModel.from_pretrained(path)
        self.tokenizer = self.tokenizer.from_pretrained(path)
        self.model.load_adapter(f"{path}/adapter")
        self.model.set_active_adapters("customer_support")
        self.model.eval()
