# Fine-tuning Guide

This guide explains how to fine-tune the customer support chatbot using different adaptation techniques.

## Overview of Adaptation Techniques

The customer support chatbot supports several adaptation techniques:

### 1. Parameter-Efficient Fine-Tuning (PEFT)

PEFT methods allow you to fine-tune large language models with minimal computational resources by updating only a small subset of parameters.

### 2. Adapters

Adapters are small neural network modules inserted between layers of a pre-trained model. They allow for efficient fine-tuning while keeping the original model weights frozen.

### 3. Low-Rank Adaptation (LoRA)

LoRA approximates weight updates during fine-tuning using low-rank matrices, significantly reducing the number of trainable parameters.

## Preparing Data for Fine-tuning

Before fine-tuning, you need to prepare your data:

```bash
# Generate sample data
python scripts/generate_sample_data.py --n-samples 500 --process
```

This will create training, validation, and test datasets in the `data/processed` directory.

If you have your own data, format it as a JSON file with the following structure:

```json
[
  {
    "user_message": "How do I reset my password?",
    "assistant_message": "To reset your password, please follow these steps..."
  },
  ...
]
```

Then process it using:

```bash
python -c "from src.data.preprocessing import prepare_conversation_data; prepare_conversation_data(data, 'data/processed/my_data')"
```

## Fine-tuning with Different Techniques

### Base Model Fine-tuning

Fine-tune the entire model:

```bash
python -m src.training.trainer --config config.yaml --model-type base --output-dir models/base_ft
```

### PEFT Fine-tuning

Fine-tune using PEFT:

```bash
python -m src.training.trainer --config config.yaml --model-type peft --output-dir models/peft_ft
```

### Adapter Fine-tuning

Fine-tune using adapters:

```bash
python -m src.training.trainer --config config.yaml --model-type adapter --output-dir models/adapter_ft
```

### LoRA Fine-tuning

Fine-tune using LoRA:

```bash
python -m src.training.trainer --config config.yaml --model-type lora --output-dir models/lora_ft
```

## Customizing Fine-tuning Parameters

You can customize fine-tuning parameters in the `config.yaml` file:

```yaml
finetuning:
  peft:
    r: 8  # Rank for low-rank approximation
    lora_alpha: 16  # Alpha parameter for LoRA
    lora_dropout: 0.05  # Dropout probability for LoRA
    target_modules: ["q_proj", "v_proj"]  # Target modules for LoRA
  adapter:
    adapter_size: 64  # Size of adapter layers
    adapter_dropout: 0.1  # Dropout probability for adapters
  lora:
    r: 8  # Rank for low-rank approximation
    alpha: 16  # Alpha parameter for LoRA
    dropout: 0.05  # Dropout probability for LoRA
    target_modules: ["q_proj", "v_proj"]  # Target modules for LoRA
  training:
    batch_size: 4  # Batch size for training
    learning_rate: 5e-5  # Learning rate
    num_epochs: 3  # Number of training epochs
    warmup_steps: 100  # Number of warmup steps
    weight_decay: 0.01  # Weight decay for optimizer
    gradient_accumulation_steps: 4  # Gradient accumulation steps
    evaluation_strategy: "steps"  # Evaluation strategy
    eval_steps: 500  # Evaluation frequency
    save_steps: 1000  # Checkpoint saving frequency
    logging_steps: 100  # Logging frequency
```

## Evaluating Fine-tuned Models

After fine-tuning, you can evaluate the model on the test set:

```bash
python -c "from src.training.evaluation import evaluate_model_on_test_set; from src.models.base_model import ChatbotModel; from transformers import AutoModelForCausalLM, AutoTokenizer; import json; model = ChatbotModel(AutoModelForCausalLM.from_pretrained('models/base_ft'), AutoTokenizer.from_pretrained('models/base_ft'), {}); with open('data/processed/customer_support_test.json', 'r') as f: test_data = json.load(f); metrics = evaluate_model_on_test_set(model, test_data); print(metrics)"
```

## Comparing Different Techniques

To compare the performance of different fine-tuning techniques, you can run the evaluation on each model and compare the metrics:

```bash
for model_type in base peft adapter lora; do
  echo "Evaluating $model_type model..."
  python -c "from src.training.evaluation import evaluate_model_on_test_set; from src.models.base_model import ChatbotModel; from transformers import AutoModelForCausalLM, AutoTokenizer; import json; model = ChatbotModel(AutoModelForCausalLM.from_pretrained('models/${model_type}_ft'), AutoTokenizer.from_pretrained('models/${model_type}_ft'), {}); with open('data/processed/customer_support_test.json', 'r') as f: test_data = json.load(f); metrics = evaluate_model_on_test_set(model, test_data); print(metrics)"
done
```

## Best Practices

- Start with a smaller model for experimentation (e.g., `distilgpt2`)
- Use PEFT techniques for larger models to save computational resources
- Monitor validation loss during training to prevent overfitting
- Experiment with different learning rates and batch sizes
- Use gradient accumulation for larger batch sizes on limited hardware
- Save checkpoints regularly during training
