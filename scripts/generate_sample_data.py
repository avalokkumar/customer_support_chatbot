#!/usr/bin/env python
"""
Script to generate sample data for the customer support chatbot.
"""

import os
import argparse
import sys

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import create_sample_data, prepare_conversation_data, prepare_preference_data
from src.utils.logger import setup_logger

# Set up logger
logger = setup_logger(__name__)

def main():
    """
    Main function to generate sample data.
    """
    parser = argparse.ArgumentParser(description="Generate sample data for the customer support chatbot")
    parser.add_argument("--output-dir", type=str, default="data/raw", help="Output directory for the sample data")
    parser.add_argument("--n-samples", type=int, default=100, help="Number of samples to generate")
    parser.add_argument("--process", action="store_true", help="Process the generated data")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate sample data
    output_path = os.path.join(args.output_dir, "customer_support_sample.json")
    create_sample_data(output_path, args.n_samples)
    
    # Process the data if requested
    if args.process:
        logger.info("Processing the generated data...")
        
        # Create processed directory
        processed_dir = os.path.join("data", "processed")
        os.makedirs(processed_dir, exist_ok=True)
        
        # Load the generated data
        import json
        with open(output_path, 'r', encoding='utf-8') as f:
            conversation_data = json.load(f)
        
        # Process conversation data
        prepare_conversation_data(
            conversation_data,
            os.path.join(processed_dir, "customer_support")
        )
        
        # Load the generated preference data
        preference_path = output_path.replace('.json', '_preference.json')
        with open(preference_path, 'r', encoding='utf-8') as f:
            preference_data = json.load(f)
        
        # Process preference data
        prepare_preference_data(
            preference_data,
            os.path.join(processed_dir, "customer_support_preference")
        )
        
        logger.info("Data processing completed!")

if __name__ == "__main__":
    main()
