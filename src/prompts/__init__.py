"""
Prompt templates for the customer support chatbot.
"""

from .few_shot import FewShotPromptTemplate
from .zero_shot import ZeroShotPromptTemplate
from .chain_of_thought import ChainOfThoughtPromptTemplate
from .role_specific import RoleSpecificPromptTemplate

__all__ = [
    "FewShotPromptTemplate",
    "ZeroShotPromptTemplate",
    "ChainOfThoughtPromptTemplate",
    "RoleSpecificPromptTemplate"
]
