#!/usr/bin/env python
"""
Test script for the customer support chatbot.
"""

import os
import sys
import unittest
import yaml

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Check if adapter-transformers is available
ADAPTERS_AVAILABLE = False
try:
    from transformers.adapters import AutoAdapterModel
    ADAPTERS_AVAILABLE = True
except ImportError:
    try:
        from adapter_transformers import AutoAdapterModel
        ADAPTERS_AVAILABLE = True
    except ImportError:
        ADAPTERS_AVAILABLE = False

from src.models.base_model import ChatbotModel
from src.prompts.few_shot import FewShotPromptTemplate
from src.prompts.zero_shot import ZeroShotPromptTemplate
from src.prompts.chain_of_thought import ChainOfThoughtPromptTemplate
from src.prompts.role_specific import RoleSpecificPromptTemplate
from src.utils.config import load_config

class MockModel:
    """Mock model for testing."""
    
    def __init__(self):
        self.device = "cpu"
        
    def generate(self, **kwargs):
        """Mock generate method."""
        return [[0, 1, 2, 3, 4, 5]]

class MockTokenizer:
    """Mock tokenizer for testing."""
    
    def __init__(self):
        self.pad_token = "[PAD]"
        self.eos_token = "[EOS]"
        self.pad_token_id = 0
        self.eos_token_id = 1
        
    def encode(self, text, **kwargs):
        """Mock encode method."""
        return [0, 1, 2, 3]
        
    def decode(self, ids, **kwargs):
        """Mock decode method."""
        return "This is a mock response."

class TestChatbot(unittest.TestCase):
    """Test cases for the customer support chatbot."""
    
    def setUp(self):
        """Set up the test environment."""
        # Create a mock configuration
        self.config = {
            "model": {
                "type": "base",
                "name": "distilgpt2",
                "max_length": 100,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50,
                "num_beams": 1,
                "no_repeat_ngram_size": 3
            },
            "prompts": {
                "system_message": "You are a helpful customer support assistant.",
                "few_shot": {
                    "examples": [
                        {
                            "user": "How do I reset my password?",
                            "assistant": "To reset your password, please follow these steps..."
                        }
                    ]
                },
                "zero_shot": {
                    "instruction": "Answer the following customer support question."
                },
                "chain_of_thought": {
                    "instruction": "Think through this customer support question step by step."
                },
                "role_specific": {
                    "role": "customer_support_agent",
                    "company_name": "TechCorp",
                    "products": [
                        {
                            "name": "SmartPhone X",
                            "description": "Our flagship smartphone."
                        }
                    ],
                    "policies": {
                        "return_period": "30 days",
                        "warranty": "1 year"
                    }
                }
            }
        }
        
        # Create mock model and tokenizer
        self.model = MockModel()
        self.tokenizer = MockTokenizer()
        
        # Create chatbot model
        self.chatbot = ChatbotModel(self.model, self.tokenizer, self.config)
        
        # Create prompt templates
        self.few_shot_template = FewShotPromptTemplate(self.config)
        self.zero_shot_template = ZeroShotPromptTemplate(self.config)
        self.chain_of_thought_template = ChainOfThoughtPromptTemplate(self.config)
        self.role_specific_template = RoleSpecificPromptTemplate(self.config)
    
    def test_chatbot_generate(self):
        """Test the chatbot generate method."""
        response = self.chatbot.generate("How do I reset my password?")
        self.assertEqual(response, "This is a mock response.")
    
    def test_few_shot_template(self):
        """Test the few-shot prompt template."""
        prompt = self.few_shot_template.format(
            message="How do I reset my password?",
            history=[]
        )
        self.assertIn("You are a helpful customer support assistant", prompt)
        self.assertIn("How do I reset my password?", prompt)
    
    def test_zero_shot_template(self):
        """Test the zero-shot prompt template."""
        prompt = self.zero_shot_template.format(
            message="How do I reset my password?",
            history=[]
        )
        self.assertIn("You are a helpful customer support assistant", prompt)
        self.assertIn("Answer the following customer support question", prompt)
        self.assertIn("How do I reset my password?", prompt)
    
    def test_chain_of_thought_template(self):
        """Test the chain-of-thought prompt template."""
        prompt = self.chain_of_thought_template.format(
            message="How do I reset my password?",
            history=[]
        )
        self.assertIn("You are a helpful customer support assistant", prompt)
        self.assertIn("Think through this customer support question step by step", prompt)
        self.assertIn("How do I reset my password?", prompt)
    
    def test_role_specific_template(self):
        """Test the role-specific prompt template."""
        prompt = self.role_specific_template.format(
            message="How do I reset my password?",
            history=[]
        )
        self.assertIn("You are a helpful customer support assistant", prompt)
        self.assertIn("customer_support_agent for TechCorp", prompt)
        self.assertIn("SmartPhone X", prompt)
        self.assertIn("return_period", prompt)
        self.assertIn("How do I reset my password?", prompt)

if __name__ == "__main__":
    unittest.main()
