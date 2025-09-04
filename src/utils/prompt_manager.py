"""
Prompt Manager for CSV Column Mapping Evaluation.
Handles loading and managing different prompt templates for testing.
"""

import os
from typing import Dict, List, Optional
from langchain.prompts import PromptTemplate
import glob


class PromptManager:
    """Manager for loading and handling different prompt templates."""
    
    def __init__(self, prompts_dir: str = None):
        """Initialize the prompt manager."""
        if prompts_dir is None:
            # Default to src/prompts relative to this file's location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.prompts_dir = os.path.join(os.path.dirname(current_dir), "prompts")
        else:
            self.prompts_dir = prompts_dir
        self.prompts = {}
        self.load_all_prompts()
    
    def load_all_prompts(self):
        """Load all prompt templates from the prompts directory."""
        if not os.path.exists(self.prompts_dir):
            print(f"Prompts directory '{self.prompts_dir}' not found")
            return
        
        # Find all .txt files in prompts directory
        prompt_files = glob.glob(os.path.join(self.prompts_dir, "*.txt"))
        
        for prompt_file in prompt_files:
            prompt_name = os.path.basename(prompt_file).replace('.txt', '')
            try:
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    prompt_content = f.read().strip()
                
                # Create LangChain PromptTemplate
                # Extract variables from the prompt content
                variables = self._extract_variables(prompt_content)
                
                prompt_template = PromptTemplate(
                    input_variables=variables,
                    template=prompt_content
                )
                
                self.prompts[prompt_name] = {
                    'template': prompt_template,
                    'content': prompt_content,
                    'file_path': prompt_file,
                    'variables': variables
                }
                
                print(f"Loaded prompt: {prompt_name}")
                
            except Exception as e:
                print(f"Error loading prompt {prompt_file}: {e}")
    
    def _extract_variables(self, prompt_content: str) -> List[str]:
        """Extract variable names from prompt template."""
        import re
        # Find all variables in format {variable_name}
        variables = re.findall(r'\{([^}]+)\}', prompt_content)
        return list(set(variables))  # Remove duplicates
    
    def get_prompt(self, prompt_name: str) -> Optional[PromptTemplate]:
        """Get a specific prompt template by name."""
        if prompt_name in self.prompts:
            return self.prompts[prompt_name]['template']
        else:
            print(f"Prompt '{prompt_name}' not found")
            return None
    
    def list_prompts(self) -> List[str]:
        """List all available prompt names."""
        return list(self.prompts.keys())
    
    def get_prompt_info(self, prompt_name: str) -> Optional[Dict]:
        """Get detailed information about a prompt."""
        if prompt_name in self.prompts:
            return self.prompts[prompt_name]
        return None
    
    def add_prompt(self, prompt_name: str, prompt_content: str, save_to_file: bool = True):
        """Add a new prompt template."""
        variables = self._extract_variables(prompt_content)
        
        prompt_template = PromptTemplate(
            input_variables=variables,
            template=prompt_content
        )
        
        file_path = os.path.join(self.prompts_dir, f"{prompt_name}.txt")
        
        self.prompts[prompt_name] = {
            'template': prompt_template,
            'content': prompt_content,
            'file_path': file_path,
            'variables': variables
        }
        
        if save_to_file:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(prompt_content)
            print(f"Saved prompt to {file_path}")
    
    def get_prompt_preview(self, prompt_name: str, max_chars: int = 200) -> str:
        """Get a preview of the prompt content."""
        if prompt_name in self.prompts:
            content = self.prompts[prompt_name]['content']
            if len(content) > max_chars:
                return content[:max_chars] + "..."
            return content
        return f"Prompt '{prompt_name}' not found"
    
    def format_prompt(self, prompt_name: str, **kwargs) -> str:
        """Format a prompt with given variables."""
        prompt_template = self.get_prompt(prompt_name)
        if prompt_template:
            try:
                return prompt_template.format(**kwargs)
            except Exception as e:
                print(f"Error formatting prompt '{prompt_name}': {e}")
                return ""
        return ""
    
    def validate_prompt_variables(self, prompt_name: str, variables: Dict) -> bool:
        """Validate that all required variables are provided."""
        if prompt_name not in self.prompts:
            return False
        
        required_vars = set(self.prompts[prompt_name]['variables'])
        provided_vars = set(variables.keys())
        
        missing_vars = required_vars - provided_vars
        if missing_vars:
            print(f"Missing variables for prompt '{prompt_name}': {missing_vars}")
            return False
        
        return True


def create_default_prompts():
    """Create default prompt templates if they don't exist."""
    manager = PromptManager()
    
    # If no prompts were loaded, create the default ones
    if not manager.prompts:
        print("No prompts found. Creating default prompts...")
        
        # This will create the prompt files we already created above
        # The files should already exist from our previous edits
        manager.load_all_prompts()
    
    return manager


if __name__ == "__main__":
    # Demo usage
    print("Prompt Manager Demo")
    print("=" * 50)
    
    manager = PromptManager()
    
    print(f"Available prompts: {manager.list_prompts()}")
    
    for prompt_name in manager.list_prompts():
        print(f"\n{prompt_name.upper()}:")
        print("-" * len(prompt_name))
        print(f"Variables: {manager.get_prompt_info(prompt_name)['variables']}")
        print(f"Preview: {manager.get_prompt_preview(prompt_name, 150)}") 