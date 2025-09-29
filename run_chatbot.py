#!/usr/bin/env python
"""
Script to run the customer support chatbot from the command line.
"""

import os
import sys
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.base_model import ChatbotModel
from src.models.peft_model import PEFTModel
from src.models.adapter_model import AdapterModel
from src.models.lora_model import LoRAModel
from src.prompts.few_shot import FewShotPromptTemplate
from src.prompts.zero_shot import ZeroShotPromptTemplate
from src.prompts.chain_of_thought import ChainOfThoughtPromptTemplate
from src.prompts.role_specific import RoleSpecificPromptTemplate
from src.utils.config import load_config
from src.utils.logger import setup_logger

# Set up logger
logger = setup_logger(__name__)

def main():
    """
    Main function to run the chatbot from the command line.
    """
    parser = argparse.ArgumentParser(description="Run the customer support chatbot")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--model-type", type=str, default=None, choices=["base", "peft", "adapter", "lora"], help="Model type")
    parser.add_argument("--model-name", type=str, default=None, help="Pre-trained model name")
    parser.add_argument("--prompt-technique", type=str, default="role-specific", 
                        choices=["few-shot", "zero-shot", "chain-of-thought", "role-specific"],
                        help="Prompting technique to use")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model_type:
        config["model"]["type"] = args.model_type
    if args.model_name:
        config["model"]["name"] = args.model_name
    
    # Load model and tokenizer
    model_name = config["model"]["name"]
    logger.info(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Make sure the tokenizer has a padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create model based on type
    model_type = config["model"]["type"]
    if model_type == "base":
        model = ChatbotModel(base_model, tokenizer, config)
    elif model_type == "peft":
        model = PEFTModel(base_model, tokenizer, config)
    elif model_type == "adapter":
        model = AdapterModel(base_model, tokenizer, config)
    elif model_type == "lora":
        model = LoRAModel(base_model, tokenizer, config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Create prompt template
    if args.prompt_technique == "few-shot":
        prompt_template = FewShotPromptTemplate(config)
    elif args.prompt_technique == "zero-shot":
        prompt_template = ZeroShotPromptTemplate(config)
    elif args.prompt_technique == "chain-of-thought":
        prompt_template = ChainOfThoughtPromptTemplate(config)
    else:  # role-specific
        prompt_template = RoleSpecificPromptTemplate(config)
    
    logger.info(f"Using {args.prompt_technique} prompting technique")
    
    # Initialize chat history
    chat_history = []
    
    # Run chat loop
    print("\nCustomer Support Chatbot")
    print("Type 'exit' to quit\n")
    
    while True:
        # Get user input
        user_input = input("You: ")
        
        # Check if user wants to exit
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Chatbot: Goodbye! Have a nice day!")
            break
        
        # Format prompt
        prompt = prompt_template.format(message=user_input, history=chat_history)
        
        # Generate response
        response = model.generate(prompt)
        
        # Update chat history
        chat_history.append([user_input, response])
        
        # Print response
        print(f"Chatbot: {response}\n")

if __name__ == "__main__":
    main()
