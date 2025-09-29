# Usage Guide

This guide explains how to use the customer support chatbot.

## Running the Chatbot

You can run the chatbot using the following command:

```bash
python app.py
```

This will start a Gradio web interface that you can access in your browser.

### Command-line Arguments

The chatbot supports several command-line arguments:

```bash
python app.py --config config.yaml --prompt-technique role-specific
```

- `--config`: Path to the configuration file (default: `config.yaml`)
- `--prompt-technique`: Prompting technique to use (default: `role-specific`)
  - Options: `few-shot`, `zero-shot`, `chain-of-thought`, `role-specific`

## Web Interface

The web interface provides a chat-like experience where you can:

1. Type your message in the input box
2. View the chatbot's response
3. See the conversation history
4. Try example queries

## Using Different Models

You can use different models by modifying the `config.yaml` file:

```yaml
model:
  type: "base"  # Options: base, peft, adapter, lora
  name: "distilgpt2"  # Model name or path
```

To use a fine-tuned model:

```yaml
model:
  type: "lora"  # Use LoRA fine-tuned model
  name: "models/lora_ft"  # Path to the fine-tuned model
```

## Customizing the Chatbot

### Changing the System Message

You can customize the system message in the `config.yaml` file:

```yaml
prompts:
  system_message: "You are a helpful customer support assistant for TechCorp. Your goal is to provide clear, concise, and accurate information to help customers with their issues."
```

### Adding Product Information

You can add or update product information in the `config.yaml` file:

```yaml
prompts:
  role_specific:
    products:
      - name: "SmartPhone X"
        description: "Our flagship smartphone with advanced camera features."
      - name: "Laptop Pro"
        description: "High-performance laptop for professionals."
      - name: "SmartWatch"
        description: "Fitness and health tracking smartwatch."
```

### Updating Company Policies

You can update company policies in the `config.yaml` file:

```yaml
prompts:
  role_specific:
    policies:
      return_period: "30 days"
      warranty: "1 year limited warranty"
      support_hours: "Monday to Friday, 9 AM to 5 PM EST"
```

## Advanced Usage

### API Integration

You can integrate the chatbot into your own application by importing the necessary components:

```python
from src.models.base_model import ChatbotModel
from src.prompts.role_specific import RoleSpecificPromptTemplate
from src.utils.config import load_config
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load configuration
config = load_config("config.yaml")

# Load model and tokenizer
model_name = config["model"]["name"]
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(model_name)

# Create chatbot model
chatbot_model = ChatbotModel(base_model, tokenizer, config)

# Create prompt template
prompt_template = RoleSpecificPromptTemplate(config)

# Generate response
def generate_response(message, history=[]):
    prompt = prompt_template.format(message=message, history=history)
    response = chatbot_model.generate(prompt)
    return response
```

### Batch Processing

You can process multiple queries in batch mode:

```python
import json

# Load queries
with open("queries.json", "r") as f:
    queries = json.load(f)

# Process queries
responses = []
for query in queries:
    response = generate_response(query)
    responses.append({"query": query, "response": response})

# Save responses
with open("responses.json", "w") as f:
    json.dump(responses, f, indent=2)
```

## Troubleshooting

### Common Issues

- **Model loading errors**: Make sure you have enough memory to load the model. Try using a smaller model if needed.
- **CUDA out of memory**: Reduce the batch size or use CPU inference.
- **Slow responses**: Use a smaller model or enable quantization for faster inference.
- **Irrelevant responses**: Try different prompting techniques or fine-tune the model on domain-specific data.

### Logging

The chatbot logs information to help with debugging. You can find the logs in the `logs` directory.

To change the logging level, modify the `config.yaml` file:

```yaml
logging:
  level: "INFO"  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
```

## Performance Optimization

### Model Quantization

You can use quantization to reduce memory usage and improve inference speed:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# Configure quantization
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,  # or load_in_4bit=True for more aggressive quantization
    llm_int8_threshold=6.0
)

# Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)
```

### CPU Offloading

If you have limited GPU memory, you can offload some layers to CPU:

```python
from transformers import AutoModelForCausalLM

# Load model with CPU offloading
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    offload_folder="offload"
)
```
