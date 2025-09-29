"""
Data preprocessing utilities for the customer support chatbot.
"""

import os
import json
import re
from typing import Dict, Any, List, Optional, Union, Tuple
import pandas as pd

def clean_text(text: str) -> str:
    """
    Clean text by removing extra whitespace, HTML tags, etc.
    
    Args:
        text: Input text
        
    Returns:
        str: Cleaned text
    """
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text

def prepare_conversation_data(
    data: List[Dict[str, Any]], 
    output_path: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    Prepare conversation data for training, validation, and testing.
    
    Args:
        data: List of conversation data
        output_path: Path to save the processed data
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
    """
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Clean the data
    cleaned_data = []
    for item in data:
        cleaned_item = {
            "user_message": clean_text(item["user_message"]),
            "assistant_message": clean_text(item["assistant_message"])
        }
        cleaned_data.append(cleaned_item)
    
    # Shuffle the data
    import random
    random.shuffle(cleaned_data)
    
    # Split the data
    n_samples = len(cleaned_data)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_data = cleaned_data[:n_train]
    val_data = cleaned_data[n_train:n_train+n_val]
    test_data = cleaned_data[n_train+n_val:]
    
    # Save the data
    with open(f"{output_path}_train.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2)
    
    with open(f"{output_path}_val.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2)
    
    with open(f"{output_path}_test.json", 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"Data split and saved: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")

def prepare_preference_data(
    data: List[Dict[str, Any]], 
    output_path: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    Prepare preference data for RLHF training.
    
    Args:
        data: List of preference data
        output_path: Path to save the processed data
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
    """
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Clean the data
    cleaned_data = []
    for item in data:
        cleaned_item = {
            "prompt": clean_text(item["prompt"]),
            "chosen": clean_text(item["chosen"]),
            "rejected": clean_text(item["rejected"])
        }
        cleaned_data.append(cleaned_item)
    
    # Shuffle the data
    import random
    random.shuffle(cleaned_data)
    
    # Split the data
    n_samples = len(cleaned_data)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_data = cleaned_data[:n_train]
    val_data = cleaned_data[n_train:n_train+n_val]
    test_data = cleaned_data[n_train+n_val:]
    
    # Save the data
    with open(f"{output_path}_train.json", 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2)
    
    with open(f"{output_path}_val.json", 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2)
    
    with open(f"{output_path}_test.json", 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"Preference data split and saved: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")

def create_sample_data(output_path: str, n_samples: int = 100) -> None:
    """
    Create sample customer support data for demonstration.
    
    Args:
        output_path: Path to save the sample data
        n_samples: Number of samples to create
    """
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Define sample user messages
    user_messages = [
        "How do I reset my password?",
        "I can't log into my account.",
        "My order hasn't arrived yet.",
        "How do I return a product?",
        "Can you help me troubleshoot my device?",
        "What are your business hours?",
        "How do I track my order?",
        "I need to change my shipping address.",
        "My product is defective.",
        "How do I cancel my subscription?"
    ]
    
    # Define sample assistant responses
    assistant_responses = [
        "To reset your password, please follow these steps:\n1. Go to the login page\n2. Click on 'Forgot Password'\n3. Enter your email address\n4. Follow the instructions sent to your email",
        "I'm sorry to hear you're having trouble logging in. Let's troubleshoot this issue. First, make sure you're using the correct email address and password. If you've forgotten your password, you can reset it using the 'Forgot Password' link on the login page.",
        "I apologize for the delay with your order. To help you better, could you please provide your order number? This will allow me to check the status of your shipment.",
        "To return a product, please follow these steps:\n1. Log into your account\n2. Go to 'Order History'\n3. Select the order with the item you want to return\n4. Click on 'Return Item'\n5. Follow the instructions to complete the return process\n\nPlease note that returns must be initiated within 30 days of delivery.",
        "I'd be happy to help you troubleshoot your device. Could you please tell me what specific issues you're experiencing? Also, what model of device are you using?",
        "Our customer support team is available Monday to Friday, from 9 AM to 5 PM EST. For urgent issues outside of these hours, you can email support@techcorp.com and we'll respond as soon as possible.",
        "You can track your order by logging into your account and going to 'Order History'. There, you'll find a 'Track' button next to your order. Alternatively, you can use the tracking number provided in your shipping confirmation email.",
        "To change your shipping address, please contact our customer support team as soon as possible at support@techcorp.com or call us at 1-800-123-4567. If your order has not been shipped yet, we can update the address for you.",
        "I'm sorry to hear that your product is defective. Please contact our customer support team at support@techcorp.com with your order number and a description of the issue. You can also include photos if possible. We'll help you get a replacement or refund.",
        "To cancel your subscription, please log into your account, go to 'Subscriptions' in your account settings, select the subscription you want to cancel, and click on 'Cancel Subscription'. If you have any issues, please contact our support team."
    ]
    
    # Create sample conversation data
    conversation_data = []
    for _ in range(n_samples):
        import random
        idx = random.randint(0, len(user_messages) - 1)
        conversation_data.append({
            "user_message": user_messages[idx],
            "assistant_message": assistant_responses[idx]
        })
    
    # Save the sample data
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(conversation_data, f, indent=2)
    
    print(f"Created {n_samples} sample conversation examples at {output_path}")
    
    # Create sample preference data
    preference_data = []
    for _ in range(n_samples // 2):  # Fewer preference examples
        idx = random.randint(0, len(user_messages) - 1)
        
        # Create a less helpful response
        less_helpful = assistant_responses[idx].split('\n')[0]  # Just the first line
        
        preference_data.append({
            "prompt": user_messages[idx],
            "chosen": assistant_responses[idx],
            "rejected": less_helpful
        })
    
    # Save the sample preference data
    preference_path = output_path.replace('.json', '_preference.json')
    with open(preference_path, 'w', encoding='utf-8') as f:
        json.dump(preference_data, f, indent=2)
    
    print(f"Created {len(preference_data)} sample preference examples at {preference_path}")
