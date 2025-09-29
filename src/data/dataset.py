"""
Dataset implementation for the customer support chatbot.
"""

import os
import json
from typing import Dict, Any, List, Optional, Union, Tuple
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

class CustomerSupportDataset(Dataset):
    """
    Dataset for customer support conversations.
    """
    
    def __init__(
        self, 
        data_path: str, 
        tokenizer: PreTrainedTokenizer, 
        max_length: int = 512,
        prompt_template: Optional[Any] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to the data file
            tokenizer: Tokenizer for encoding the data
            max_length: Maximum sequence length
            prompt_template: Optional prompt template for formatting
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_template = prompt_template
        
        # Load data
        self.data = self._load_data(data_path)
        
    def _load_data(self, data_path: str) -> List[Dict[str, str]]:
        """
        Load data from file.
        
        Args:
            data_path: Path to the data file
            
        Returns:
            List[Dict[str, str]]: List of conversation examples
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
    
    def __len__(self) -> int:
        """
        Get the number of examples in the dataset.
        
        Returns:
            int: Number of examples
        """
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get an example from the dataset.
        
        Args:
            idx: Index of the example
            
        Returns:
            Dict[str, torch.Tensor]: Tokenized example
        """
        example = self.data[idx]
        
        # Format the example using the prompt template if provided
        if self.prompt_template:
            input_text = self.prompt_template.format(
                message=example["user_message"],
                history=[]  # No history for training examples
            )
            target_text = example["assistant_message"]
        else:
            # Default format: user message followed by assistant message
            input_text = f"Customer: {example['user_message']}\nSupport:"
            target_text = example["assistant_message"]
        
        # Tokenize input and target
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Create labels (same as input_ids but with -100 for input tokens)
        labels = inputs["input_ids"].clone()
        
        # Find the position of "Support:" in the tokenized input
        input_text_tokens = self.tokenizer.encode(input_text)
        support_tokens = self.tokenizer.encode("Support:")
        
        # Find the end position of "Support:" in the tokenized input
        support_end_pos = len(input_text_tokens)
        for i in range(len(input_text_tokens) - len(support_tokens) + 1):
            if input_text_tokens[i:i+len(support_tokens)] == support_tokens:
                support_end_pos = i + len(support_tokens)
                break
        
        # Set labels to -100 for input tokens (we don't want to compute loss on them)
        labels[:, :support_end_pos] = -100
        
        # Remove batch dimension
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        labels = labels.squeeze(0)
        
        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": labels
        }

class PreferenceDataset(Dataset):
    """
    Dataset for preference learning (RLHF).
    """
    
    def __init__(
        self, 
        data_path: str, 
        tokenizer: PreTrainedTokenizer, 
        max_length: int = 512
    ):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to the data file
            tokenizer: Tokenizer for encoding the data
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        self.data = self._load_data(data_path)
        
    def _load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """
        Load data from file.
        
        Args:
            data_path: Path to the data file
            
        Returns:
            List[Dict[str, Any]]: List of preference examples
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
    
    def __len__(self) -> int:
        """
        Get the number of examples in the dataset.
        
        Returns:
            int: Number of examples
        """
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get an example from the dataset.
        
        Args:
            idx: Index of the example
            
        Returns:
            Dict[str, torch.Tensor]: Tokenized example
        """
        example = self.data[idx]
        
        # Tokenize prompt, chosen, and rejected responses
        prompt_tokens = self.tokenizer(
            example["prompt"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        chosen_tokens = self.tokenizer(
            example["chosen"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        rejected_tokens = self.tokenizer(
            example["rejected"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Remove batch dimension
        prompt_tokens = {k: v.squeeze(0) for k, v in prompt_tokens.items()}
        chosen_tokens = {k: v.squeeze(0) for k, v in chosen_tokens.items()}
        rejected_tokens = {k: v.squeeze(0) for k, v in rejected_tokens.items()}
        
        return {
            "prompt_input_ids": prompt_tokens["input_ids"],
            "prompt_attention_mask": prompt_tokens["attention_mask"],
            "chosen_input_ids": chosen_tokens["input_ids"],
            "chosen_attention_mask": chosen_tokens["attention_mask"],
            "rejected_input_ids": rejected_tokens["input_ids"],
            "rejected_attention_mask": rejected_tokens["attention_mask"]
        }
