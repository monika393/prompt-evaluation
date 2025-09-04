"""
Column mapping agent using LangChain for intelligent schema mapping.
"""

from typing import Dict, List, Optional, Any
from langchain.llms.base import LLM
from langchain_openai import ChatOpenAI

from .schema_parser import SchemaParser
from .output_parser import ColumnMappingOutputParser
from ..utils.prompt_manager import PromptManager
import config


class ColumnMappingAgent:
    """LangChain-powered agent for intelligent column mapping between database schemas."""
    
    def __init__(self, llm: Optional[LLM] = None, prompt_name: str = "detailed_mapping_prompt"):
        """Initialize the mapping agent."""
        self.llm = llm or ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            temperature=config.OPENAI_TEMPERATURE,
            model=config.OPENAI_MODEL
        )
        self.output_parser = ColumnMappingOutputParser()
        self.schema_parser = SchemaParser()
        self.prompt_manager = PromptManager()
        self.current_prompt_name = prompt_name
        
        # Load the specified prompt template
        self.mapping_prompt = self.prompt_manager.get_prompt(prompt_name)
        
        # Require prompt files - no hardcoded prompts
        if self.mapping_prompt is None:
            available_prompts = self.prompt_manager.list_prompts()
            if available_prompts:
                fallback_prompt = available_prompts[0]
                print(f"Prompt '{prompt_name}' not found. Using fallback: {fallback_prompt}")
                self.mapping_prompt = self.prompt_manager.get_prompt(fallback_prompt)
                self.current_prompt_name = fallback_prompt
            else:
                raise ValueError("No prompt templates found in prompts directory. Please add .txt files with prompt templates.")
    
    def set_prompt(self, prompt_name: str) -> bool:
        """Change the current prompt template."""
        new_prompt = self.prompt_manager.get_prompt(prompt_name)
        if new_prompt is not None:
            self.mapping_prompt = new_prompt
            self.current_prompt_name = prompt_name
            print(f"Switched to prompt: {prompt_name}")
            return True
        else:
            print(f"Prompt '{prompt_name}' not found. Current prompt unchanged.")
            return False
    
    def get_available_prompts(self) -> List[str]:
        """Get list of available prompt templates."""
        return self.prompt_manager.list_prompts()
    
    def get_current_prompt_name(self) -> str:
        """Get the name of the currently active prompt."""
        return self.current_prompt_name
    
    def map_columns(self, test_case: Dict) -> List[Dict]:
        """Generate column mappings for a given test case."""
        try:
            # Parse schemas
            source_schema, target_schema = self.schema_parser.parse_schema_from_test_case(test_case)
            
            # Validate schemas
            schema_issues = self.schema_parser.validate_schema_compatibility(source_schema, target_schema)
            if schema_issues['errors']:
                raise ValueError(f"Schema validation errors: {schema_issues['errors']}")
            
            # Format sample data
            source_samples = self.schema_parser.parse_sample_data(
                test_case.get("source_samples", ""), 
                source_schema["columns"]
            )
            target_samples = self.schema_parser.parse_sample_data(
                test_case.get("target_samples", ""), 
                target_schema["columns"]
            )
            
            # Create context description
            context = f"Migration from {source_schema['system']} to {target_schema['system']}. {test_case.get('description', '')}"
            
            # Generate the prompt
            formatted_prompt = self._format_prompt(
                source_schema, target_schema, source_samples, target_samples, context
            )
            
            # Get LLM response
            response = self.llm.invoke(formatted_prompt)
            
            # Parse the response
            if hasattr(response, 'content'):
                mappings = self.output_parser.parse(response.content)
            else:
                mappings = self.output_parser.parse(str(response))
            
            return mappings
            
        except Exception as e:
            print(f"Error generating column mappings: {e}")
            return []
    
    def _format_prompt(self, source_schema: Dict, target_schema: Dict, 
                      source_samples: str, target_samples: str, context: str) -> str:
        """Format the prompt with schema information."""
        try:
            # Try the new format first (for prompt files)
            return self.mapping_prompt.format(
                source_system=source_schema["system"],
                source_table=source_schema["table_name"],
                source_columns=", ".join(source_schema["columns"]),
                source_types=", ".join(source_schema["types"]),
                source_samples=source_samples,
                target_system=target_schema["system"],
                target_table=target_schema["table_name"],
                target_columns=", ".join(target_schema["columns"]),
                target_types=", ".join(target_schema["types"]),
                target_samples=target_samples,
                context=context
            )
        except KeyError as e:
            # If the prompt uses different variable names, try common alternatives
            try:
                return self.mapping_prompt.format(
                    source_schema=source_schema,
                    target_schema=target_schema,
                    source_samples=source_samples,
                    target_samples=target_samples,
                    context=context
                )
            except KeyError:
                raise ValueError(f"Prompt template variables don't match expected format. Missing: {e}")
    
    def batch_map_columns(self, test_cases: List[Dict]) -> Dict[str, List[Dict]]:
        """Generate mappings for multiple test cases."""
        results = {}
        
        for test_case in test_cases:
            case_id = test_case["case_id"]
            print(f"Processing case: {case_id}")
            
            try:
                mappings = self.map_columns(test_case)
                results[case_id] = mappings
            except Exception as e:
                print(f"Error processing case {case_id}: {e}")
                results[case_id] = []
        
        return results
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get information about the current agent configuration."""
        return {
            'current_prompt': self.current_prompt_name,
            'available_prompts': self.get_available_prompts(),
            'llm_model': getattr(self.llm, 'model_name', 'unknown'),
            'temperature': getattr(self.llm, 'temperature', 'unknown')
        } 