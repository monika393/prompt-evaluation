#!/usr/bin/env python3
"""
Test script to verify the modular LangChain CSV Column Mapping Evaluator setup.
"""

import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.data_loader import DataLoader
from src.core.mapping_agent import ColumnMappingAgent
from src.utils.prompt_manager import PromptManager
import config


def test_prompt_loading():
    """Test if prompt templates can be loaded correctly."""
    print("Testing prompt loading...")
    
    try:
        prompt_manager = PromptManager()
        available_prompts = prompt_manager.list_prompts()
        
        print(f"✓ Found {len(available_prompts)} prompt templates")
        for prompt_name in available_prompts:
            print(f"  - {prompt_name}")
        
        if not available_prompts:
            print("✗ No prompt templates found!")
            return False
        
        return True
    except Exception as e:
        print(f"✗ Error loading prompts: {e}")
        return False


def test_data_loading():
    """Test if CSV files can be loaded correctly."""
    print("\nTesting data loading...")
    
    try:
        data_loader = DataLoader()
        
        # Test loading test cases
        test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
        print(f"✓ Loaded {len(test_cases)} test cases")
        
        # Test loading expected mappings
        expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
        print(f"✓ Loaded expected mappings for {len(expected_mappings)} cases")
        
        # Test data consistency
        issues = data_loader.validate_data_consistency(test_cases, expected_mappings)
        if any(issues.values()):
            print("⚠ Data consistency issues found:")
            for issue_type, issue_list in issues.items():
                if issue_list:
                    print(f"  {issue_type}: {len(issue_list)} issues")
        else:
            print("✓ Data consistency validation passed")
        
        return True
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False


def test_mapping_agent():
    """Test if the mapping agent can be initialized and used."""
    print("\nTesting mapping agent...")
    
    try:
        # Initialize agent
        agent = ColumnMappingAgent()
        print(f"✓ Initialized mapping agent with prompt: {agent.get_current_prompt_name()}")
        
        # Test prompt switching
        available_prompts = agent.get_available_prompts()
        if len(available_prompts) > 1:
            second_prompt = available_prompts[1]
            success = agent.set_prompt(second_prompt)
            if success:
                print(f"✓ Successfully switched to prompt: {second_prompt}")
            else:
                print("✗ Failed to switch prompts")
                return False
        
        # Test agent info
        info = agent.get_agent_info()
        print(f"✓ Agent info: {info['current_prompt']}, Model: {info.get('llm_model', 'unknown')}")
        
        return True
    except Exception as e:
        print(f"✗ Error testing mapping agent: {e}")
        return False


def test_dependencies():
    """Test if required dependencies are installed."""
    print("\nTesting dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'langchain', 'langchain_openai',
        'sklearn', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} (not installed)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True


def test_file_structure():
    """Test if the modular file structure is correct."""
    print("\nTesting file structure...")
    
    expected_structure = {
        'src/': ['__init__.py'],
        'src/core/': ['__init__.py', 'data_loader.py', 'mapping_agent.py', 'schema_parser.py', 'output_parser.py'],
        'src/utils/': ['__init__.py', 'prompt_manager.py'],
        'src/evaluation/': ['__init__.py', 'evaluator.py', 'metrics.py', 'langchain_evaluator.py', 'multi_prompt_evaluator.py'],
        'src/prompts/': ['detailed_mapping_prompt.txt', 'concise_mapping_prompt.txt', 'step_by_step_prompt.txt'],
        'csv/': ['csv_mapping_test_cases.csv', 'expected_mappings.csv']
    }
    
    all_good = True
    
    for directory, expected_files in expected_structure.items():
        dir_path = Path(directory)
        if not dir_path.exists():
            print(f"✗ Missing directory: {directory}")
            all_good = False
            continue
        
        print(f"✓ Directory exists: {directory}")
        
        for expected_file in expected_files:
            file_path = dir_path / expected_file
            if file_path.exists():
                print(f"  ✓ {expected_file}")
            else:
                print(f"  ✗ Missing: {expected_file}")
                all_good = False
    
    return all_good


def test_environment():
    """Test environment configuration."""
    print("\nTesting environment configuration...")
    
    # Check for OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        print("✓ OPENAI_API_KEY is set")
    else:
        print("! OPENAI_API_KEY not set (required for full functionality)")
    
    # Check config file
    try:
        import config
        print(f"✓ Config loaded - Test cases: {config.TEST_CASES_FILE}")
        print(f"✓ Config loaded - Expected mappings: {config.EXPECTED_MAPPINGS_FILE}")
    except Exception as e:
        print(f"✗ Error loading config: {e}")
        return False
    
    return True


def run_all_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("LANGCHAIN CSV COLUMN MAPPING EVALUATOR - MODULAR SETUP TEST")
    print("=" * 70)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Dependencies", test_dependencies),
        ("Environment", test_environment),
        ("Prompt Loading", test_prompt_loading),
        ("Data Loading", test_data_loading),
        ("Mapping Agent", test_mapping_agent),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * len(test_name))
        
        if test_func():
            passed += 1
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed! The modular setup is ready to use.")
        print("\nNext steps:")
        print("1. Set your OPENAI_API_KEY in a .env file")
        print("2. Run: python demo_new.py")
        print("3. Explore the modular architecture in src/")
    else:
        print("✗ Some tests failed. Please check the issues above.")
        return False
    
    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 