"""
LangChain Column Mapping Evaluator

A comprehensive framework for evaluating LLM-based column mapping between database schemas.
"""

__version__ = "1.0.0"
__author__ = "LangChain Evaluator Team"

from .core.mapping_agent import ColumnMappingAgent
from .core.data_loader import DataLoader
from .utils.prompt_manager import PromptManager
from .evaluation.evaluator import Evaluator
from .evaluation.multi_prompt_evaluator import MultiPromptEvaluator
from .evaluation.langchain_evaluator import LangChainEvaluator

__all__ = [
    "ColumnMappingAgent",
    "DataLoader", 
    "PromptManager",
    "Evaluator",
    "MultiPromptEvaluator",
    "LangChainEvaluator"
] 