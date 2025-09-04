#!/usr/bin/env python3
"""
Simple LangChain CSV Column Mapping Evaluation Demo

This module provides a streamlined evaluation framework for testing CSV column mapping 
prompts using both LangChain's evaluation framework and traditional metrics. It tests 
all available prompts on all test cases and provides comprehensive analysis including:

- LangChain criteria-based evaluation (accuracy, completeness, confidence)
- Traditional metrics (accuracy, precision, recall, F1-score)
- Detailed analysis of failed test cases
- Prompt performance comparison and recommendations

Usage:
    python simple_demo.py

The demo will automatically:
1. Load test cases and expected mappings
2. Test each prompt template on all cases
3. Generate comprehensive evaluation reports
4. Show detailed failure analysis
5. Provide recommendations for prompt selection

Author: LangChain Evaluator Team
Version: 1.0
"""

import sys
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import asyncio

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.data_loader import DataLoader
from src.core.mapping_agent import ColumnMappingAgent
from src.utils.prompt_manager import PromptManager
from src.evaluation.langchain_evaluator import LangChainEvaluator
from src.evaluation.metrics import MetricsCalculator
import config


async def evaluate_single_prompt(prompt_name: str, test_cases: List[Dict], 
                                expected_mappings: Dict, data_loader: DataLoader) -> Dict:
    """
    Evaluate a single prompt template on all test cases using LangChain evaluator.
    
    This function performs comprehensive evaluation of a specific prompt by:
    1. Initializing a ColumnMappingAgent with the specified prompt
    2. Running LangChain's criteria-based evaluation
    3. Computing traditional metrics for comparison
    4. Aggregating results across all test cases
    
    Args:
        prompt_name (str): Name of the prompt template to evaluate
        test_cases (List[Dict]): List of test case dictionaries containing schema info
        expected_mappings (Dict): Dictionary mapping case_id to expected mapping lists
        data_loader (DataLoader): Instance for data loading operations
        
    Returns:
        Dict: Evaluation results containing:
            - prompt_name: Name of the evaluated prompt
            - langchain_results: List of LangChain evaluation results
            - traditional_results: List of traditional metric results
            
    Raises:
        Exception: If prompt initialization or evaluation fails
    """
    print(f"Testing prompt: {prompt_name}")
    print("-" * 40)
    
    # Initialize agent with this prompt
    agent = ColumnMappingAgent(prompt_name=prompt_name)
    
    # Initialize LangChain evaluator
    evaluator = LangChainEvaluator(agent, data_loader)
    
    # Run LangChain evaluation
    langchain_results = await evaluator.evaluate_all_cases(test_cases, expected_mappings)
    
    # Calculate traditional metrics for comparison
    traditional_results = []
    for test_case in test_cases:
        case_id = test_case['case_id']
        if case_id in expected_mappings:
            try:
                # Generate predictions using the agent
                predicted_mappings = agent.map_columns(test_case)
                # Calculate traditional metrics
                metrics = MetricsCalculator.calculate_mapping_metrics(
                    predicted_mappings, expected_mappings[case_id]
                )
                traditional_results.append({
                    'case_id': case_id,
                    'difficulty': test_case['difficulty'],
                    'predicted_mappings': predicted_mappings,
                    'traditional_metrics': metrics,
                    'success': True
                })
            except Exception as e:
                traditional_results.append({
                    'case_id': case_id,
                    'difficulty': test_case['difficulty'],
                    'predicted_mappings': [],
                    'traditional_metrics': None,
                    'success': False,
                    'error': str(e)
                })
    
    return {
        'prompt_name': prompt_name,
        'langchain_results': langchain_results,
        'traditional_results': traditional_results
    }


async def evaluate_all_prompts_on_all_cases() -> Dict[str, Dict]:
    """
    Test all available prompts on all test cases and generate comprehensive comparison.
    
    This is the main evaluation function that:
    1. Loads test data and discovers available prompts
    2. Evaluates each prompt on all test cases
    3. Computes average performance metrics
    4. Generates comparison summary and failure analysis
    
    Returns:
        Dict[str, Dict]: Dictionary mapping prompt names to their evaluation results,
                        where each result contains langchain_results and traditional_results
                        
    Raises:
        Exception: If data loading or evaluation setup fails
    """
    print("=" * 80)
    print("SIMPLE LANGCHAIN CSV COLUMN MAPPING EVALUATION")
    print("=" * 80)
    
    # Load test data
    print("Loading data...")
    data_loader = DataLoader()
    test_cases = data_loader.load_test_cases(config.TEST_CASES_FILE)
    expected_mappings = data_loader.load_expected_mappings(config.EXPECTED_MAPPINGS_FILE)
    
    print(f"✓ Loaded {len(test_cases)} test cases")
    print(f"✓ Loaded expected mappings for {len(expected_mappings)} cases")
    
    # Discover available prompts
    prompt_manager = PromptManager()
    available_prompts = prompt_manager.list_prompts()
    print(f"✓ Found {len(available_prompts)} prompt templates: {available_prompts}")
    print()
    
    # Evaluate each prompt
    all_results = {}
    
    for prompt_name in available_prompts:
        result = await evaluate_single_prompt(prompt_name, test_cases, expected_mappings, data_loader)
        all_results[prompt_name] = result
        
        # Display immediate results for this prompt
        _display_prompt_summary(result)
    
    # Generate comprehensive comparison
    generate_comparison_summary(all_results, available_prompts)
    
    # Show detailed failure analysis
    show_failed_cases(all_results, available_prompts)
    
    return all_results


def _display_prompt_summary(result: Dict) -> None:
    """
    Display summary statistics for a single prompt's evaluation results.
    
    Args:
        result (Dict): Evaluation result dictionary containing langchain_results 
                      and traditional_results
    """
    langchain_results = result['langchain_results']
    traditional_results = result['traditional_results']
    prompt_name = result['prompt_name']
    
    # Calculate LangChain averages
    if langchain_results:
        avg_langchain_score = sum(r.get('overall_score', 0) for r in langchain_results) / len(langchain_results)
        avg_accuracy_score = sum(r.get('accuracy_score', 0) for r in langchain_results) / len(langchain_results)
        avg_completeness_score = sum(r.get('completeness_score', 0) for r in langchain_results) / len(langchain_results)
    else:
        avg_langchain_score = avg_accuracy_score = avg_completeness_score = 0
    
    # Calculate traditional metrics averages
    successful_traditional = [r for r in traditional_results if r['success'] and r['traditional_metrics']]
    if successful_traditional:
        avg_traditional_accuracy = sum(r['traditional_metrics'].accuracy for r in successful_traditional) / len(successful_traditional)
        avg_traditional_precision = sum(r['traditional_metrics'].precision for r in successful_traditional) / len(successful_traditional)
        avg_traditional_recall = sum(r['traditional_metrics'].recall for r in successful_traditional) / len(successful_traditional)
        avg_traditional_f1 = sum(r['traditional_metrics'].f1_score for r in successful_traditional) / len(successful_traditional)
    else:
        avg_traditional_accuracy = avg_traditional_precision = avg_traditional_recall = avg_traditional_f1 = 0
    
    # Display summary
    print(f"\nResults for {prompt_name}:")
    print(f"  Cases processed: {len(traditional_results)}")
    print(f"  LangChain results: {len(langchain_results)}")
    print(f"  Traditional successful: {len(successful_traditional)}")
    print()
    print("  LangChain Evaluation:")
    print(f"    Overall Score: {avg_langchain_score:.3f}")
    print(f"    Accuracy Score: {avg_accuracy_score:.3f}")
    print(f"    Completeness Score: {avg_completeness_score:.3f}")
    print()
    print("  Traditional Metrics:")
    print(f"    Accuracy: {avg_traditional_accuracy:.3f}")
    print(f"    Precision: {avg_traditional_precision:.3f}")
    print(f"    Recall: {avg_traditional_recall:.3f}")
    print(f"    F1-Score: {avg_traditional_f1:.3f}")
    print()


def generate_comparison_summary(all_results: Dict[str, Dict], prompt_names: List[str]) -> None:
    """
    Generate and display comprehensive comparison summary of all prompts.
    
    This function creates detailed performance comparisons including:
    - LangChain evaluation scores (overall, accuracy, completeness)
    - Traditional metrics (accuracy, precision, recall, F1-score)
    - Best performing prompts by different criteria
    
    Args:
        all_results (Dict[str, Dict]): Complete evaluation results for all prompts
        prompt_names (List[str]): List of prompt names to compare
    """
    print("=" * 80)
    print("PROMPT COMPARISON SUMMARY")
    print("=" * 80)
    
    # LangChain evaluation scores comparison
    print("LANGCHAIN EVALUATION SCORES:")
    print("-" * 50)
    print(f"{'Prompt':<25} {'Overall':<10} {'Accuracy':<10} {'Complete':<10}")
    print("-" * 55)
    
    for prompt_name in prompt_names:
        result = all_results[prompt_name]
        langchain_results = result['langchain_results']
        
        if langchain_results:
            avg_overall = sum(r.get('overall_score', 0) for r in langchain_results) / len(langchain_results)
            avg_accuracy = sum(r.get('accuracy_score', 0) for r in langchain_results) / len(langchain_results)
            avg_completeness = sum(r.get('completeness_score', 0) for r in langchain_results) / len(langchain_results)
        else:
            avg_overall = avg_accuracy = avg_completeness = 0
            
        print(f"{prompt_name:<25} {avg_overall:<10.3f} {avg_accuracy:<10.3f} {avg_completeness:<10.3f}")
    
    print()
    
    # Traditional metrics comparison
    print("TRADITIONAL METRICS:")
    print("-" * 50)
    print(f"{'Prompt':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
    print("-" * 75)
    
    for prompt_name in prompt_names:
        result = all_results[prompt_name]
        traditional_results = result['traditional_results']
        successful = [r for r in traditional_results if r['success'] and r['traditional_metrics']]
        
        if successful:
            avg_accuracy = sum(r['traditional_metrics'].accuracy for r in successful) / len(successful)
            avg_precision = sum(r['traditional_metrics'].precision for r in successful) / len(successful)
            avg_recall = sum(r['traditional_metrics'].recall for r in successful) / len(successful)
            avg_f1 = sum(r['traditional_metrics'].f1_score for r in successful) / len(successful)
        else:
            avg_accuracy = avg_precision = avg_recall = avg_f1 = 0
            
        print(f"{prompt_name:<25} {avg_accuracy:<10.3f} {avg_precision:<10.3f} {avg_recall:<10.3f} {avg_f1:<10.3f}")
    
    print()
    
    # Generate recommendations
    _generate_recommendations(all_results, prompt_names)


def _generate_recommendations(all_results: Dict[str, Dict], prompt_names: List[str]) -> None:
    """
    Generate and display recommendations for prompt selection.
    
    Args:
        all_results (Dict[str, Dict]): Complete evaluation results for all prompts
        prompt_names (List[str]): List of prompt names to analyze
    """
    print("RECOMMENDATIONS:")
    print("-" * 40)
    
    # Find best prompt by LangChain overall score
    def get_langchain_score(prompt_name: str) -> float:
        results = all_results[prompt_name]['langchain_results']
        return sum(r.get('overall_score', 0) for r in results) / len(results) if results else 0
    
    best_langchain_prompt = max(prompt_names, key=get_langchain_score)
    best_langchain_score = get_langchain_score(best_langchain_prompt)
    
    # Find best prompt by traditional accuracy
    def get_traditional_accuracy(prompt_name: str) -> float:
        results = all_results[prompt_name]['traditional_results']
        successful = [r for r in results if r['success'] and r['traditional_metrics']]
        return sum(r['traditional_metrics'].accuracy for r in successful) / len(successful) if successful else 0
    
    best_traditional_prompt = max(prompt_names, key=get_traditional_accuracy)
    best_traditional_accuracy = get_traditional_accuracy(best_traditional_prompt)
    
    print(f"• Best by LangChain evaluation: {best_langchain_prompt} (overall score: {best_langchain_score:.3f})")
    print(f"• Best by traditional metrics: {best_traditional_prompt} (accuracy: {best_traditional_accuracy:.3f})")


def show_failed_cases(all_results: Dict[str, Dict], prompt_names: List[str]) -> None:
    """
    Show detailed analysis of failed test cases for each prompt.
    
    This function provides comprehensive failure analysis including:
    - Complete failures (cases that threw exceptions)
    - Low accuracy cases (accuracy < 0.5)
    - Predicted vs expected mappings comparison
    - LangChain evaluation details for worst cases
    
    Args:
        all_results (Dict[str, Dict]): Complete evaluation results for all prompts
        prompt_names (List[str]): List of prompt names to analyze
    """
    print("=" * 80)
    print("FAILED TEST CASES ANALYSIS")
    print("=" * 80)
    
    for prompt_name in prompt_names:
        result = all_results[prompt_name]
        traditional_results = result['traditional_results']
        langchain_results = result['langchain_results']
        
        # Identify different types of failures
        failed_cases = [r for r in traditional_results if not r['success']]
        low_accuracy_cases = [r for r in traditional_results 
                             if r['success'] and r['traditional_metrics'] 
                             and r['traditional_metrics'].accuracy < 0.5]
        
        print(f"\n{prompt_name}:")
        print("-" * len(prompt_name))
        
        # Show complete failures
        if failed_cases:
            print(f"Complete Failures ({len(failed_cases)} cases):")
            for failed in failed_cases:
                print(f"  {failed['case_id']} ({failed['difficulty']}): {failed.get('error', 'Unknown error')}")
        
        # Show low accuracy cases with detailed analysis
        if low_accuracy_cases:
            print(f"Low Accuracy Cases ({len(low_accuracy_cases)} cases with accuracy < 0.5):")
            for low_acc in low_accuracy_cases:
                _display_case_failure_details(low_acc)
        
        # Show worst LangChain evaluated cases
        if langchain_results:
            _display_worst_langchain_cases(langchain_results)
        
        # Summary message if no significant failures
        if not failed_cases and not low_accuracy_cases:
            print("  No significant failures found!")


def _display_case_failure_details(case_result: Dict) -> None:
    """
    Display detailed failure analysis for a single low-accuracy case.
    
    Args:
        case_result (Dict): Case result containing predictions and metrics
    """
    print(f"  {case_result['case_id']} ({case_result['difficulty']}): "
          f"accuracy {case_result['traditional_metrics'].accuracy:.3f}")
    
    # Show predicted mappings
    predicted = case_result['predicted_mappings']
    print(f"    Predicted mappings ({len(predicted)}):")
    for pred in predicted[:3]:  # Show first 3
        source_col = pred.get('source_column', 'N/A')
        target_col = pred.get('target_column', 'N/A')
        confidence = pred.get('confidence_score', 0)
        print(f"      {source_col} → {target_col} (conf: {confidence:.2f})")
    
    if len(predicted) > 3:
        print(f"      ... and {len(predicted) - 3} more")


def _display_worst_langchain_cases(langchain_results: List[Dict]) -> None:
    """
    Display LangChain evaluation details for the worst performing cases.
    
    Args:
        langchain_results (List[Dict]): List of LangChain evaluation results
    """
    worst_cases = sorted(langchain_results, key=lambda x: x.get('overall_score', 0))[:3]
    if worst_cases:
        print(f"Worst LangChain Evaluated Cases:")
        for worst in worst_cases:
            case_id = worst.get('case_id', 'N/A')
            overall_score = worst.get('overall_score', 0)
            reasoning = worst.get('accuracy_reasoning', 'N/A')
            print(f"  {case_id}: overall {overall_score:.3f}")
            print(f"    Accuracy reasoning: {reasoning[:100]}...")


def main() -> None:
    """
    Main function to run the LangChain evaluation demo.
    
    This function:
    1. Validates environment setup (API keys, etc.)
    2. Runs the comprehensive evaluation
    3. Displays results and provides user guidance
    
    Raises:
        SystemExit: If environment validation fails
    """
    try:
        # Validate environment setup
        if not config.OPENAI_API_KEY:
            print("ERROR: OPENAI_API_KEY not found in environment variables.")
            print("Please create a .env file with your OpenAI API key.")
            print("See env_template.txt for an example.")
            return
        
        print("Starting LangChain evaluation demo...")
        print("This will test all prompts on all test cases using LangChain evaluation framework.\n")
        
        # Run the comprehensive evaluation (async)
        results = asyncio.run(evaluate_all_prompts_on_all_cases())
        
        # Display completion message and guidance
        print("\n" + "=" * 80)
        print("EVALUATION COMPLETE!")
        print("=" * 80)
        print("Results have been generated and displayed above, including:")
        print("• LangChain evaluation scores")
        print("• Traditional performance metrics")
        print("• Detailed analysis of failed cases")
        print("• Recommendations for prompt selection")
        print("\nNext steps:")
        print("1. Use debug_cases.py to analyze specific difficult cases")
        print("2. Iterate on prompt improvements based on failure analysis")
        print("3. Re-run evaluation to measure improvements")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("Please check your setup and try again.")


if __name__ == "__main__":
    main() 