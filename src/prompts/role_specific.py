"""
Role-specific prompting implementation for the customer support chatbot.
"""

from typing import Dict, Any, List

class RoleSpecificPromptTemplate:
    """
    Role-specific prompt template for the chatbot.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the role-specific prompt template.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.system_message = config["prompts"]["system_message"]
        self.role_config = config["prompts"]["role_specific"]
        self.role = self.role_config["role"]
        self.company_name = self.role_config["company_name"]
        self.products = self.role_config["products"]
        self.policies = self.role_config["policies"]
    
    def format(self, message: str, history: List[List[str]]) -> str:
        """
        Format the prompt using role-specific approach.
        
        Args:
            message: Current user message
            history: Chat history
            
        Returns:
            str: Formatted prompt
        """
        # Start with system message
        prompt = f"{self.system_message}\n\n"
        
        # Add role-specific context
        prompt += f"You are a {self.role} for {self.company_name}. "
        prompt += f"You have access to information about the following products:\n\n"
        
        # Add product information
        for product in self.products:
            prompt += f"- {product['name']}: {product['description']}\n"
        
        prompt += "\nYou should follow these company policies:\n\n"
        
        # Add policy information
        for policy_name, policy_value in self.policies.items():
            prompt += f"- {policy_name.replace('_', ' ').title()}: {policy_value}\n"
        
        prompt += "\nYour goal is to provide helpful, accurate, and concise support to customers.\n\n"
        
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
