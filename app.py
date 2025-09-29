#!/usr/bin/env python
"""
Customer Support Chatbot Application

This is the main entry point for the customer support chatbot application.
It provides an interactive chat interface for users to interact with the chatbot.
"""

import os
import argparse
import yaml
from typing import Dict, Any, List, Optional

import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.models.base_model import ChatbotModel
from src.models.peft_model import PEFTModel
from src.models.adapter_model import AdapterModel
from src.models.lora_model import LoRAModel
from src.prompts.few_shot import FewShotPromptTemplate
from src.prompts.zero_shot import ZeroShotPromptTemplate
from src.prompts.chain_of_thought import ChainOfThoughtPromptTemplate
from src.prompts.role_specific import RoleSpecificPromptTemplate

# Set up logger
logger = setup_logger(__name__)

def load_model(config: Dict[str, Any]) -> ChatbotModel:
    """
    Load the appropriate model based on configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        ChatbotModel: Initialized chatbot model
    """
    model_type = config["model"]["type"]
    model_name = config["model"]["name"]
    
    logger.info(f"Loading {model_type} model: {model_name}")
    
    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Make sure the tokenizer has a padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if model_type == "base":
        return ChatbotModel(base_model, tokenizer, config)
    elif model_type == "peft":
        return PEFTModel(base_model, tokenizer, config)
    elif model_type == "adapter":
        return AdapterModel(base_model, tokenizer, config)
    elif model_type == "lora":
        return LoRAModel(base_model, tokenizer, config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def load_prompt_template(config: Dict[str, Any], technique: str):
    """
    Load the appropriate prompt template based on the specified technique.
    
    Args:
        config: Configuration dictionary
        technique: Prompting technique to use
        
    Returns:
        Prompt template object
    """
    logger.info(f"Using {technique} prompting technique")
    
    if technique == "few-shot":
        return FewShotPromptTemplate(config)
    elif technique == "zero-shot":
        return ZeroShotPromptTemplate(config)
    elif technique == "chain-of-thought":
        return ChainOfThoughtPromptTemplate(config)
    elif technique == "role-specific":
        return RoleSpecificPromptTemplate(config)
    else:
        raise ValueError(f"Unsupported prompting technique: {technique}")

def chat_interface(message: str, history: List[List[str]], model: ChatbotModel, prompt_template) -> str:
    """
    Process user message and generate a response.
    
    Args:
        message: User message
        history: Chat history
        model: Chatbot model
        prompt_template: Prompt template
        
    Returns:
        str: Chatbot response
    """
    # Format prompt based on history and current message
    prompt = prompt_template.format(message=message, history=history)
    
    # Generate response
    response = model.generate(prompt)
    
    logger.info(f"User: {message}")
    logger.info(f"Bot: {response}")
    
    return response

def main():
    """Main function to run the chatbot application."""
    parser = argparse.ArgumentParser(description="Customer Support Chatbot")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--prompt-technique", type=str, default="role-specific", 
                        choices=["few-shot", "zero-shot", "chain-of-thought", "role-specific"],
                        help="Prompting technique to use")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Load model
    model = load_model(config)
    
    # Load prompt template
    prompt_template = load_prompt_template(config, args.prompt_technique)
    
    # Create Gradio interface
    gr.ChatInterface(
        fn=lambda message, history: chat_interface(message, history, model, prompt_template),
        title="Customer Support Chatbot",
        description=f"A chatbot using {config['model']['type']} model with {args.prompt_technique} prompting",
        theme="soft",
        examples=[
            "How do I reset my password?",
            "I can't log into my account.",
            "What are your business hours?",
            "How do I return a product?",
            "Can you help me troubleshoot my device?"
        ],
        cache_examples=False,
    ).launch(share=config["app"]["share"], server_name=config["app"]["host"], server_port=config["app"]["port"])

if __name__ == "__main__":
    main()
