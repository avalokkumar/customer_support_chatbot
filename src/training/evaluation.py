"""
Evaluation metrics for the customer support chatbot.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(predictions: List[int], labels: List[int]) -> float:
    """
    Compute evaluation metrics for the model.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        
    Returns:
        float: F1 score
    """
    # Compute accuracy
    accuracy = accuracy_score(labels, predictions)
    
    # Compute precision, recall, and F1 score
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    # Return F1 score as the main metric
    return f1

def evaluate_responses(
    generated_responses: List[str], 
    reference_responses: List[str]
) -> Dict[str, float]:
    """
    Evaluate generated responses against reference responses.
    
    Args:
        generated_responses: Model-generated responses
        reference_responses: Reference (ground truth) responses
        
    Returns:
        Dict[str, float]: Evaluation metrics
    """
    try:
        from rouge import Rouge
        rouge = Rouge()
        scores = rouge.get_scores(generated_responses, reference_responses, avg=True)
        
        # Extract ROUGE scores
        rouge_1_f = scores['rouge-1']['f']
        rouge_2_f = scores['rouge-2']['f']
        rouge_l_f = scores['rouge-l']['f']
        
        # Compute average ROUGE score
        avg_rouge = (rouge_1_f + rouge_2_f + rouge_l_f) / 3
        
        return {
            'rouge-1': rouge_1_f,
            'rouge-2': rouge_2_f,
            'rouge-l': rouge_l_f,
            'avg_rouge': avg_rouge
        }
    except ImportError:
        print("ROUGE metrics require the 'rouge' package. Please install it with 'pip install rouge'.")
        return {
            'rouge-1': 0.0,
            'rouge-2': 0.0,
            'rouge-l': 0.0,
            'avg_rouge': 0.0
        }

def evaluate_model_on_test_set(
    model: Any,
    test_data: List[Dict[str, str]],
    prompt_template: Optional[Any] = None
) -> Dict[str, float]:
    """
    Evaluate the model on a test set.
    
    Args:
        model: Trained model
        test_data: Test dataset
        prompt_template: Optional prompt template
        
    Returns:
        Dict[str, float]: Evaluation metrics
    """
    generated_responses = []
    reference_responses = []
    
    for example in test_data:
        # Format the prompt
        if prompt_template:
            prompt = prompt_template.format(
                message=example["user_message"],
                history=[]
            )
        else:
            prompt = f"Customer: {example['user_message']}\nSupport:"
        
        # Generate response
        generated = model.generate(prompt)
        generated_responses.append(generated)
        reference_responses.append(example["assistant_message"])
    
    # Compute metrics
    metrics = evaluate_responses(generated_responses, reference_responses)
    
    return metrics
