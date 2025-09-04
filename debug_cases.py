#!/usr/bin/env python3
"""
Debug Tool for CSV Column Mapping Cases

This module provides comprehensive debugging and analysis tools for CSV column mapping 
evaluation cases. It helps identify why certain test cases fail and provides specific 
suggestions for iterative prompt improvement.

Key Features:
- Detailed case-by-case analysis with schema comparison
- Prompt performance comparison on specific difficult cases
- Common failure pattern identification across all test cases
- Specific prompt improvement suggestions based on failure analysis
- Interactive debugging session for iterative development

Usage:
    # Interactive mode (recommended)
    python debug_cases.py
    
    # Command-line mode
    python debug_cases.py analyze CASE_ID [PROMPT_NAME]
    python debug_cases.py compare CASE_ID
    python debug_cases.py patterns
    python debug_cases.py suggest CASE_ID

The tool is designed to support iterative prompt engineering by:
1. Identifying specific failure modes in difficult cases
2. Comparing prompt performance to find the best approach
3. Providing actionable suggestions for prompt improvements
4. Tracking common patterns across multiple failure types

Author: LangChain Evaluator Team
Version: 1.0
"""

import sys
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple, Optional, Set
import json

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.data_loader import DataLoader
from src.core.mapping_agent import ColumnMappingAgent
from src.utils.prompt_manager import PromptManager
from src.evaluation.metrics import MetricsCalculator
import config


def analyze_case_in_detail(case_id: str, prompt_name: str = "detailed_mapping_prompt") -> None:
    """
    Perform comprehensive analysis of a specific test case to understand failure modes.
    
    This function provides deep insight into why a particular case fails by:
    1. Displaying complete case details (schemas, samples, expected mappings)
    2. Running the mapping agent and showing predictions
    3. Computing detailed performance metrics
    4. Breaking down correct predictions, false positives, and false negatives
    5. Providing reasoning analysis where available
    
    Args:
        case_id (str): Unique identifier for the test case to analyze
        prompt_name (str, optional): Name of the prompt template to use for analysis.
                                   Defaults to "detailed_mapping_prompt"
    
    Raises:
        ValueError: If case_id is not found in the test cases
        RuntimeError: If agent initialization or evaluation fails
    """
    print(f"=" * 80)
    print(f"DETAILED ANALYSIS: {case_id} with {prompt_name}")
    print(f"=" * 80)
    
    # Load test data
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
    
    # Find the specific case
    test_case = _find_test_case(test_cases, case_id)
    if not test_case:
        print(f"Case {case_id} not found!")
        return
    
    expected = expected_mappings.get(case_id, [])
    if not expected:
        print(f"No expected mappings found for {case_id}!")
        return
    
    # Display case details
    _display_case_details(test_case, expected)
    
    # Run agent analysis
    _run_agent_analysis(test_case, expected, prompt_name)


def _find_test_case(test_cases: List[Dict], case_id: str) -> Optional[Dict]:
    """
    Find a specific test case by ID.
    
    Args:
        test_cases (List[Dict]): List of all test cases
        case_id (str): Case ID to find
        
    Returns:
        Optional[Dict]: Test case dictionary if found, None otherwise
    """
    for case in test_cases:
        if case['case_id'] == case_id:
            return case
    return None


def _display_case_details(test_case: Dict, expected_mappings: List[Dict]) -> None:
    """
    Display comprehensive details about a test case including schemas and expected mappings.
    
    Args:
        test_case (Dict): Test case dictionary containing schema information
        expected_mappings (List[Dict]): List of expected mapping dictionaries
    """
    print(f"CASE DETAILS:")
    print(f"  ID: {test_case['case_id']}")
    print(f"  Difficulty: {test_case['difficulty']}")
    print(f"  Scenario: {test_case['scenario_type']}")
    print(f"  Description: {test_case['description']}")
    print()
    
    # Display source schema
    print(f"SOURCE SCHEMA:")
    print(f"  Table: {test_case['source_table']} ({test_case['source_system']})")
    source_cols = test_case['source_columns'].split('|')
    source_types = test_case['source_types'].split('|')
    for col, typ in zip(source_cols, source_types):
        print(f"    {col} ({typ})")
    print(f"  Sample data: {test_case.get('source_samples', 'N/A')}")
    print()
    
    # Display target schema
    print(f"TARGET SCHEMA:")
    print(f"  Table: {test_case['target_table']} ({test_case['target_system']})")
    target_cols = test_case['target_columns'].split('|')
    target_types = test_case['target_types'].split('|')
    for col, typ in zip(target_cols, target_types):
        print(f"    {col} ({typ})")
    print(f"  Sample data: {test_case.get('target_samples', 'N/A')}")
    print()
    
    # Display expected mappings
    _display_expected_mappings(expected_mappings)


def _display_expected_mappings(expected_mappings: List[Dict]) -> None:
    """
    Display expected mappings with detailed information.
    
    Args:
        expected_mappings (List[Dict]): List of expected mapping dictionaries
    """
    correct_mappings = [m for m in expected_mappings if m['is_correct_mapping'] == 1]
    incorrect_mappings = [m for m in expected_mappings if m['is_correct_mapping'] == 0]
    
    print(f"EXPECTED MAPPINGS:")
    print(f"  Correct mappings ({len(correct_mappings)}):")
    for mapping in correct_mappings:
        print(f"    {mapping['source_column']} → {mapping['target_column']} "
              f"(confidence: {mapping['confidence_score']}, type: {mapping['mapping_type']})")
        if mapping.get('transformation_notes'):
            print(f"      Note: {mapping['transformation_notes']}")
    
    if incorrect_mappings:
        print(f"  Incorrect mappings ({len(incorrect_mappings)}):")
        for mapping in incorrect_mappings:
            print(f"    {mapping['source_column']} ↛ {mapping['target_column']} "
                  f"(should NOT map)")
    print()


def _run_agent_analysis(test_case: Dict, expected_mappings: List[Dict], prompt_name: str) -> None:
    """
    Run the mapping agent on a test case and provide detailed analysis.
    
    Args:
        test_case (Dict): Test case to analyze
        expected_mappings (List[Dict]): Expected mappings for comparison
        prompt_name (str): Prompt template name to use
    """
    agent = ColumnMappingAgent(prompt_name=prompt_name)
    
    try:
        print(f"AGENT PREDICTION (using {prompt_name}):")
        predicted_mappings = agent.map_columns(test_case)
        
        # Display predictions
        print(f"  Predicted mappings ({len(predicted_mappings)}):")
        for mapping in predicted_mappings:
            source_col = mapping.get('source_column', 'N/A')
            target_col = mapping.get('target_column', 'N/A')
            confidence = mapping.get('confidence_score', 0)
            print(f"    {source_col} → {target_col} (confidence: {confidence:.2f})")
            if mapping.get('reasoning'):
                print(f"      Reasoning: {mapping['reasoning']}")
        print()
        
        # Calculate and display metrics
        metrics = MetricsCalculator.calculate_mapping_metrics(predicted_mappings, expected_mappings)
        _display_performance_metrics(metrics)
        
        # Detailed breakdown analysis
        _display_detailed_breakdown(predicted_mappings, expected_mappings)
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()


def _display_performance_metrics(metrics) -> None:
    """
    Display performance metrics in a formatted way.
    
    Args:
        metrics: MappingMetrics object containing performance scores
    """
    print(f"PERFORMANCE METRICS:")
    print(f"  Accuracy: {metrics.accuracy:.3f}")
    print(f"  Precision: {metrics.precision:.3f}")
    print(f"  Recall: {metrics.recall:.3f}")
    print(f"  F1-Score: {metrics.f1_score:.3f}")
    print()


def _display_detailed_breakdown(predicted_mappings: List[Dict], expected_mappings: List[Dict]) -> None:
    """
    Display detailed breakdown of correct predictions, false positives, and false negatives.
    
    Args:
        predicted_mappings (List[Dict]): Agent's predicted mappings
        expected_mappings (List[Dict]): Ground truth mappings
    """
    # Convert to sets for comparison
    predicted_pairs = {(m.get('source_column'), m.get('target_column')) for m in predicted_mappings}
    expected_pairs = {(m['source_column'], m['target_column']) 
                     for m in expected_mappings if m['is_correct_mapping'] == 1}
    
    correct_predictions = predicted_pairs.intersection(expected_pairs)
    false_positives = predicted_pairs - expected_pairs
    false_negatives = expected_pairs - predicted_pairs
    
    print(f"DETAILED BREAKDOWN:")
    print(f"  Correct predictions ({len(correct_predictions)}):")
    for pair in correct_predictions:
        print(f"    ✓ {pair[0]} → {pair[1]}")
    
    print(f"  False positives ({len(false_positives)}):")
    for pair in false_positives:
        print(f"    ✗ {pair[0]} → {pair[1]} (agent predicted, but shouldn't)")
    
    print(f"  False negatives ({len(false_negatives)}):")
    for pair in false_negatives:
        print(f"    ✗ {pair[0]} → {pair[1]} (agent missed, should have predicted)")
    print()


def compare_prompts_on_case(case_id: str) -> Optional[Dict[str, Dict]]:
    """
    Compare performance of all available prompts on a specific test case.
    
    This function helps identify which prompt works best for a particular type of 
    difficult case, enabling targeted prompt selection and improvement strategies.
    
    Args:
        case_id (str): Unique identifier for the test case to analyze
        
    Returns:
        Optional[Dict[str, Dict]]: Dictionary mapping prompt names to their results,
                                 or None if case not found
                                 
    Raises:
        ValueError: If case_id is not found in test cases
    """
    print(f"=" * 80)
    print(f"PROMPT COMPARISON FOR CASE: {case_id}")
    print(f"=" * 80)
    
    # Load data and discover prompts
    prompt_manager = PromptManager()
    available_prompts = prompt_manager.list_prompts()
    
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
    
    # Find the specific case
    test_case = _find_test_case(test_cases, case_id)
    if not test_case:
        print(f"Case {case_id} not found!")
        return None
    
    expected = expected_mappings.get(case_id, [])
    
    print(f"Case: {test_case['description']} ({test_case['difficulty']})")
    print(f"Expected correct mappings: {len([m for m in expected if m['is_correct_mapping'] == 1])}")
    print()
    
    # Test each prompt
    results = {}
    for prompt_name in available_prompts:
        results[prompt_name] = _test_single_prompt_on_case(prompt_name, test_case, expected)
    
    # Display summary and recommendations
    _display_prompt_comparison_summary(results, available_prompts)
    
    return results


def _test_single_prompt_on_case(prompt_name: str, test_case: Dict, expected_mappings: List[Dict]) -> Dict:
    """
    Test a single prompt on a specific case and return results.
    
    Args:
        prompt_name (str): Name of the prompt to test
        test_case (Dict): Test case dictionary
        expected_mappings (List[Dict]): Expected mappings for comparison
        
    Returns:
        Dict: Results dictionary containing predictions, metrics, and success status
    """
    print(f"Testing with {prompt_name}:")
    print("-" * 40)
    
    try:
        agent = ColumnMappingAgent(prompt_name=prompt_name)
        predicted_mappings = agent.map_columns(test_case)
        metrics = MetricsCalculator.calculate_mapping_metrics(predicted_mappings, expected_mappings)
        
        result = {
            'predicted_mappings': predicted_mappings,
            'metrics': metrics,
            'success': True
        }
        
        print(f"  Predictions: {len(predicted_mappings)}")
        print(f"  Accuracy: {metrics.accuracy:.3f}")
        print(f"  Precision: {metrics.precision:.3f}")
        print(f"  Recall: {metrics.recall:.3f}")
        
        # Show top predictions
        for i, mapping in enumerate(predicted_mappings[:3]):
            source_col = mapping.get('source_column', 'N/A')
            target_col = mapping.get('target_column', 'N/A')
            confidence = mapping.get('confidence_score', 0)
            print(f"    {i+1}. {source_col} → {target_col} (conf: {confidence:.2f})")
        
    except Exception as e:
        result = {
            'predicted_mappings': [],
            'metrics': None,
            'success': False,
            'error': str(e)
        }
        print(f"  ERROR: {e}")
    
    print()
    return result


def _display_prompt_comparison_summary(results: Dict[str, Dict], prompt_names: List[str]) -> None:
    """
    Display summary and recommendations from prompt comparison.
    
    Args:
        results (Dict[str, Dict]): Results from all prompt tests
        prompt_names (List[str]): List of prompt names tested
    """
    print("SUMMARY:")
    print("-" * 40)
    
    successful_prompts = [p for p in prompt_names if results[p]['success']]
    if successful_prompts:
        best_prompt = max(successful_prompts, 
                         key=lambda p: results[p]['metrics'].accuracy)
        best_accuracy = results[best_prompt]['metrics'].accuracy
        print(f"Best prompt: {best_prompt} (accuracy: {best_accuracy:.3f})")
    else:
        print("All prompts failed on this case!")


def identify_common_failure_patterns() -> Dict[str, List[str]]:
    """
    Identify and categorize common failure patterns across all test cases.
    
    This function analyzes all test cases to identify systematic issues that could
    guide overall prompt improvement strategies. It categorizes failures into:
    - Schema mismatches (different column counts)
    - Complex transformations (many-to-one, calculated fields)
    - Domain-specific terminology issues
    - Data type transformation problems
    - Naming convention challenges
    
    Returns:
        Dict[str, List[str]]: Dictionary mapping failure pattern names to lists of 
                             case IDs exhibiting those patterns
                             
    Raises:
        RuntimeError: If data loading or analysis fails
    """
    print(f"=" * 80)
    print(f"COMMON FAILURE PATTERN ANALYSIS")
    print(f"=" * 80)
    
    # Load data
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
    
    # Get available prompts
    prompt_manager = PromptManager()
    available_prompts = prompt_manager.list_prompts()
    
    # Initialize failure pattern categories
    failure_patterns = {
        'schema_mismatch': [],       # Different number of columns
        'complex_transformations': [], # Many-to-one, one-to-many, calculated
        'domain_specific': [],       # Requires domain knowledge
        'data_type_issues': [],      # Type mismatches
        'naming_conventions': [],    # Difficult naming patterns
    }
    
    # Analyze each case
    for test_case in test_cases:
        case_id = test_case['case_id']
        expected = expected_mappings.get(case_id, [])
        
        if not expected:
            continue
        
        # Test with first available prompt (representative)
        if _is_case_failing(test_case, expected, available_prompts[0]):
            _categorize_failure(test_case, failure_patterns)
    
    # Display results
    _display_failure_patterns(failure_patterns, test_cases)
    
    return failure_patterns


def _is_case_failing(test_case: Dict, expected_mappings: List[Dict], prompt_name: str) -> bool:
    """
    Check if a case is failing (accuracy < 0.5) with a given prompt.
    
    Args:
        test_case (Dict): Test case to check
        expected_mappings (List[Dict]): Expected mappings
        prompt_name (str): Prompt to test with
        
    Returns:
        bool: True if the case is failing, False otherwise
    """
    try:
        agent = ColumnMappingAgent(prompt_name=prompt_name)
        predicted_mappings = agent.map_columns(test_case)
        metrics = MetricsCalculator.calculate_mapping_metrics(predicted_mappings, expected_mappings)
        return metrics.accuracy < 0.5
    except Exception:
        return True  # Consider exceptions as failures


def _categorize_failure(test_case: Dict, failure_patterns: Dict[str, List[str]]) -> None:
    """
    Categorize a failing case into appropriate failure pattern categories.
    
    Args:
        test_case (Dict): Test case to categorize
        failure_patterns (Dict[str, List[str]]): Dictionary to update with categorization
    """
    case_id = test_case['case_id']
    
    # Schema complexity analysis
    source_cols = len(test_case['source_columns'].split('|'))
    target_cols = len(test_case['target_columns'].split('|'))
    
    if abs(source_cols - target_cols) > 2:
        failure_patterns['schema_mismatch'].append(case_id)
    
    # Scenario type analysis
    scenario = test_case['scenario_type']
    if scenario in ['column_split', 'column_merge', 'calculated_field']:
        failure_patterns['complex_transformations'].append(case_id)
    
    if scenario in ['domain_context', 'system_specific']:
        failure_patterns['domain_specific'].append(case_id)
    
    if 'type_change' in scenario:
        failure_patterns['data_type_issues'].append(case_id)
    
    if scenario in ['multi_language', 'ai_generated', 'legacy_migration']:
        failure_patterns['naming_conventions'].append(case_id)


def _display_failure_patterns(failure_patterns: Dict[str, List[str]], test_cases: List[Dict]) -> None:
    """
    Display identified failure patterns with case details.
    
    Args:
        failure_patterns (Dict[str, List[str]]): Categorized failure patterns
        test_cases (List[Dict]): All test cases for lookup
    """
    print("FAILURE PATTERNS:")
    for pattern, cases in failure_patterns.items():
        if cases:
            print(f"\n{pattern.upper().replace('_', ' ')} ({len(cases)} cases):")
            for case_id in cases:
                case = next(c for c in test_cases if c['case_id'] == case_id)
                print(f"  {case_id}: {case['description']}")


def suggest_prompt_improvements(case_id: str) -> None:
    """
    Analyze a failed case and suggest specific prompt improvements.
    
    This function provides actionable recommendations for improving prompts based on
    the specific failure modes observed in a test case. It analyzes schema complexity,
    transformation types, domain requirements, and provides concrete examples of
    prompt additions that could help.
    
    Args:
        case_id (str): Case ID to analyze for improvement suggestions
        
    Raises:
        ValueError: If case_id is not found in test cases
    """
    print(f"=" * 80)
    print(f"PROMPT IMPROVEMENT SUGGESTIONS FOR: {case_id}")
    print(f"=" * 80)
    
    # Load data
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
    
    test_case = _find_test_case(test_cases, case_id)
    if not test_case:
        print(f"Case {case_id} not found!")
        return
    
    expected = expected_mappings.get(case_id, [])
    
    # Display case context
    print(f"Case: {test_case['description']}")
    print(f"Scenario: {test_case['scenario_type']}")
    print(f"Difficulty: {test_case['difficulty']}")
    print()
    
    # Analyze and generate suggestions
    suggestions = _generate_improvement_suggestions(test_case, expected)
    
    # Display suggestions
    print("SUGGESTED PROMPT IMPROVEMENTS:")
    for i, suggestion in enumerate(suggestions, 1):
        print(f"{i}. {suggestion}")
    
    print()
    
    # Provide concrete examples
    _provide_prompt_examples(suggestions)


def _generate_improvement_suggestions(test_case: Dict, expected_mappings: List[Dict]) -> List[str]:
    """
    Generate specific improvement suggestions based on case analysis.
    
    Args:
        test_case (Dict): Test case to analyze
        expected_mappings (List[Dict]): Expected mappings for the case
        
    Returns:
        List[str]: List of improvement suggestions
    """
    suggestions = []
    
    # Schema complexity analysis
    source_cols = test_case['source_columns'].split('|')
    target_cols = test_case['target_columns'].split('|')
    correct_mappings = [m for m in expected_mappings if m['is_correct_mapping'] == 1]
    
    if len(source_cols) != len(target_cols):
        if len(source_cols) > len(target_cols):
            suggestions.append("Add guidance for many-to-one mappings (multiple source columns to single target)")
        else:
            suggestions.append("Add guidance for one-to-many mappings (single source to multiple targets)")
    
    # Transformation type analysis
    transformation_types = {m['mapping_type'] for m in correct_mappings}
    if 'calculated' in transformation_types:
        suggestions.append("Add instructions for identifying calculated/derived fields")
    if 'split' in transformation_types:
        suggestions.append("Add examples of column splitting (e.g., full_name → first_name, last_name)")
    if 'merge' in transformation_types:
        suggestions.append("Add examples of column merging (e.g., street, city → full_address)")
    
    # Scenario-specific suggestions
    scenario = test_case['scenario_type']
    if scenario == 'domain_context':
        suggestions.append("Add domain-specific terminology guidance (accounting, medical, etc.)")
    if scenario == 'multi_language':
        suggestions.append("Add multilingual column name handling")
    if scenario == 'legacy_migration':
        suggestions.append("Add legacy system format handling (fixed-width, mainframe)")
    
    # Data type analysis
    source_types = set(test_case['source_types'].split('|'))
    target_types = set(test_case['target_types'].split('|'))
    if source_types != target_types:
        suggestions.append("Add data type transformation guidance")
    
    return suggestions


def _provide_prompt_examples(suggestions: List[str]) -> None:
    """
    Provide concrete prompt examples based on suggestions.
    
    Args:
        suggestions (List[str]): List of improvement suggestions
    """
    print("EXAMPLE PROMPT ADDITIONS:")
    
    suggestions_text = ' '.join(suggestions)
    
    if 'many-to-one' in suggestions_text:
        print("\nFor many-to-one mappings:")
        print("```")
        print("When multiple source columns map to a single target column:")
        print("- Look for target columns that combine information")
        print("- Consider concatenation, aggregation, or selection patterns")
        print("- Example: first_name + last_name → full_name")
        print("```")
    
    if 'calculated' in suggestions_text:
        print("\nFor calculated fields:")
        print("```")
        print("When target columns are calculated from source columns:")
        print("- Look for mathematical relationships (base_amount + tax → total)")
        print("- Consider business rules and formulas")
        print("- Mark confidence lower for derived mappings")
        print("```")
    
    if 'domain' in suggestions_text:
        print("\nFor domain-specific terminology:")
        print("```")
        print("Consider domain-specific synonyms:")
        print("- Accounting: debit/credit, account/ledger, balance/amount")
        print("- Medical: patient/client, diagnosis/condition, prescription/medication")
        print("- HR: employee/staff, salary/compensation, department/division")
        print("```")


def interactive_debug_session() -> None:
    """
    Run an interactive debugging session for iterative prompt improvement.
    
    This function provides a menu-driven interface for debugging and improving
    prompts. It allows users to:
    1. Analyze specific cases in detail
    2. Compare prompt performance on difficult cases
    3. Identify common failure patterns
    4. Get specific improvement suggestions
    5. Browse available difficult cases
    
    The interactive mode is designed for iterative development workflows where
    users can quickly analyze failures, implement improvements, and re-test.
    """
    print("=" * 80)
    print("INTERACTIVE PROMPT DEBUGGING SESSION")
    print("=" * 80)
    
    # Load data and categorize cases
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    
    difficult_cases = [case for case in test_cases if case['difficulty'] in ['difficult', 'extreme']]
    medium_cases = [case for case in test_cases if case['difficulty'] == 'medium']
    
    print(f"Found {len(difficult_cases)} difficult/extreme cases and {len(medium_cases)} medium cases")
    print()
    
    # Interactive menu loop
    while True:
        _display_debug_menu()
        
        choice = input("\nSelect an option (1-6): ").strip()
        
        if choice == '1':
            _handle_detailed_analysis()
        elif choice == '2':
            _handle_prompt_comparison()
        elif choice == '3':
            identify_common_failure_patterns()
        elif choice == '4':
            _handle_improvement_suggestions()
        elif choice == '5':
            _display_case_lists(difficult_cases, medium_cases)
        elif choice == '6':
            break
        else:
            print("Invalid choice. Please try again.")
        
        print("\n" + "-" * 80 + "\n")


def _display_debug_menu() -> None:
    """Display the interactive debugging menu options."""
    print("OPTIONS:")
    print("1. Analyze a specific case in detail")
    print("2. Compare prompts on a difficult case")
    print("3. Identify common failure patterns")
    print("4. Get improvement suggestions for a case")
    print("5. List all difficult cases")
    print("6. Exit")


def _handle_detailed_analysis() -> None:
    """Handle user input for detailed case analysis."""
    case_id = input("Enter case ID to analyze: ").strip()
    prompt_name = input("Enter prompt name (or press Enter for default): ").strip()
    if not prompt_name:
        prompt_name = "detailed_mapping_prompt"
    analyze_case_in_detail(case_id, prompt_name)


def _handle_prompt_comparison() -> None:
    """Handle user input for prompt comparison."""
    case_id = input("Enter case ID to compare prompts: ").strip()
    compare_prompts_on_case(case_id)


def _handle_improvement_suggestions() -> None:
    """Handle user input for improvement suggestions."""
    case_id = input("Enter case ID for improvement suggestions: ").strip()
    suggest_prompt_improvements(case_id)


def _display_case_lists(difficult_cases: List[Dict], medium_cases: List[Dict]) -> None:
    """
    Display lists of difficult and medium cases for user reference.
    
    Args:
        difficult_cases (List[Dict]): List of difficult/extreme cases
        medium_cases (List[Dict]): List of medium difficulty cases
    """
    print("\nDIFFICULT/EXTREME CASES:")
    for case in difficult_cases:
        print(f"  {case['case_id']}: {case['description']} ({case['difficulty']})")
    
    print("\nMEDIUM CASES:")
    for case in medium_cases:
        print(f"  {case['case_id']}: {case['description']} ({case['difficulty']})")


def main() -> None:
    """
    Main entry point for the debugging tool.
    
    Supports both command-line and interactive modes:
    - Command-line: python debug_cases.py COMMAND [ARGS]
    - Interactive: python debug_cases.py (no arguments)
    
    Command-line commands:
    - analyze CASE_ID [PROMPT_NAME]: Detailed analysis of a specific case
    - compare CASE_ID: Compare all prompts on a specific case
    - patterns: Identify common failure patterns
    - suggest CASE_ID: Get improvement suggestions for a case
    """
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "analyze" and len(sys.argv) > 2:
            case_id = sys.argv[2]
            prompt_name = sys.argv[3] if len(sys.argv) > 3 else "detailed_mapping_prompt"
            analyze_case_in_detail(case_id, prompt_name)
            
        elif command == "compare" and len(sys.argv) > 2:
            case_id = sys.argv[2]
            compare_prompts_on_case(case_id)
            
        elif command == "patterns":
            identify_common_failure_patterns()
            
        elif command == "suggest" and len(sys.argv) > 2:
            case_id = sys.argv[2]
            suggest_prompt_improvements(case_id)
            
        else:
            print("Usage:")
            print("  python debug_cases.py analyze CASE_ID [PROMPT_NAME]")
            print("  python debug_cases.py compare CASE_ID")
            print("  python debug_cases.py patterns")
            print("  python debug_cases.py suggest CASE_ID")
            print("  python debug_cases.py  # Interactive mode")
    else:
        interactive_debug_session()


if __name__ == "__main__":
    main() 