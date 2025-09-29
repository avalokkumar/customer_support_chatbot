#!/usr/bin/env python
"""
Script to set up the customer support chatbot project and run the chatbot.
"""

import os
import sys
import argparse
import subprocess

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logger

# Set up logger
logger = setup_logger(__name__)

def setup_project():
    """
    Set up the customer support chatbot project.
    """
    logger.info("Setting up the customer support chatbot project...")
    
    # Create necessary directories
    directories = [
        "data/raw",
        "data/processed",
        "data/finetuned",
        "models",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")
    
    # Generate sample data
    logger.info("Generating sample data...")
    subprocess.run(["python", "scripts/generate_sample_data.py", "--n-samples", "100", "--process"])
    
    logger.info("Project setup completed!")

def run_chatbot(args):
    """
    Run the customer support chatbot.
    
    Args:
        args: Command-line arguments
    """
    logger.info("Running the customer support chatbot...")
    
    # Build command
    cmd = ["python", "app.py"]
    
    if args.config:
        cmd.extend(["--config", args.config])
    
    if args.prompt_technique:
        cmd.extend(["--prompt-technique", args.prompt_technique])
    
    # Run chatbot
    subprocess.run(cmd)

def main():
    """
    Main function to set up the project and run the chatbot.
    """
    parser = argparse.ArgumentParser(description="Set up the customer support chatbot project and run the chatbot")
    parser.add_argument("--setup", action="store_true", help="Set up the project")
    parser.add_argument("--run", action="store_true", help="Run the chatbot")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--prompt-technique", type=str, default="role-specific", 
                        choices=["few-shot", "zero-shot", "chain-of-thought", "role-specific"],
                        help="Prompting technique to use")
    args = parser.parse_args()
    
    # Set up project if requested
    if args.setup:
        setup_project()
    
    # Run chatbot if requested
    if args.run:
        run_chatbot(args)
    
    # If no action specified, show help
    if not args.setup and not args.run:
        parser.print_help()

if __name__ == "__main__":
    main()
