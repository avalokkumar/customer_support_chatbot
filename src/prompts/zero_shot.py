"""
Zero-shot prompting implementation for the customer support chatbot.
"""

from typing import Dict, Any, List

class ZeroShotPromptTemplate:
    """
    Zero-shot prompt template for the chatbot.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the zero-shot prompt template.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.system_message = config["prompts"]["system_message"]
        self.instruction = config["prompts"]["zero_shot"]["instruction"]
    
    def format(self, message: str, history: List[List[str]]) -> str:
        """
        Format the prompt using zero-shot approach.
        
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
        prompt += "Support:"
        
        return prompt
