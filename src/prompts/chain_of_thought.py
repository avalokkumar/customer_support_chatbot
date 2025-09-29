"""
Chain-of-thought prompting implementation for the customer support chatbot.
"""

from typing import Dict, Any, List

class ChainOfThoughtPromptTemplate:
    """
    Chain-of-thought prompt template for the chatbot.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the chain-of-thought prompt template.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.system_message = config["prompts"]["system_message"]
        self.instruction = config["prompts"]["chain_of_thought"]["instruction"]
    
    def format(self, message: str, history: List[List[str]]) -> str:
        """
        Format the prompt using chain-of-thought approach.
        
        Args:
            message: Current user message
            history: Chat history
            
        Returns:
            str: Formatted prompt
        """
        # Start with system message
        prompt = f"{self.system_message}\n\n"
        
        # Add instruction
        prompt += f"{self.instruction}\n\n"
        
        # Add chat history
        if history:
            prompt += "Previous conversation:\n\n"
            for user_msg, bot_msg in history:
                prompt += f"Customer: {user_msg}\n"
                prompt += f"Support: {bot_msg}\n\n"
        
        # Add current message
        prompt += f"Customer: {message}\n"
        prompt += "Support (thinking step by step): Let me think through this carefully to provide the best answer.\n\n"
        prompt += "1. First, I need to understand what the customer is asking.\n"
        prompt += "2. Then, I'll identify the key issue or question.\n"
        prompt += "3. Next, I'll determine the most helpful information to provide.\n"
        prompt += "4. Finally, I'll formulate a clear and concise response.\n\n"
        prompt += "Based on my analysis, here's my response:\n\n"
        prompt += "Support:"
        
        return prompt
