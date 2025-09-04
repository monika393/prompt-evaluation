"""
Multi-Prompt Evaluator for Column Mapping using the modular architecture.
This module tests different prompt templates and compares their performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import json
import time
from dataclasses import dataclass

from ..core.mapping_agent import ColumnMappingAgent
from ..core.data_loader import DataLoader
from .evaluator import Evaluator
from .langchain_evaluator import LangChainEvaluator
from .metrics import MetricsCalculator


@dataclass
class PromptComparisonResult:
    """Results for comparing multiple prompts."""
    prompt_name: str
    case_id: str
    difficulty: str
    scenario_type: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confidence_avg: float
    execution_time: float
    meets_threshold: bool
    threshold: float


class MultiPromptEvaluator:
    """Evaluator that tests multiple prompts and compares their performance."""
    
    def __init__(self, data_loader: DataLoader, use_langchain_eval: bool = False):
        """Initialize the multi-prompt evaluator."""
        self.data_loader = data_loader
        self.use_langchain_eval = use_langchain_eval
        self.metrics_calculator = MetricsCalculator()
        self.results = []
        
    def evaluate_single_prompt_case(self, 
                                  prompt_name: str,
                                  test_case: Dict, 
                                  expected_mappings: List[Dict]) -> PromptComparisonResult:
        """Evaluate a single test case with a specific prompt."""
        
        # Create agent with specific prompt
        agent = ColumnMappingAgent(prompt_name=prompt_name)
        
        start_time = time.time()
        
        # Generate predictions
        predicted_mappings = agent.map_columns(test_case)
        
        execution_time = time.time() - start_time
        
        # Calculate metrics using the metrics calculator
        metrics = self.metrics_calculator.calculate_mapping_metrics(
            predicted_mappings, expected_mappings
        )
        
        # Check threshold
        threshold = float(test_case['min_accuracy_threshold'])
        meets_threshold = metrics.accuracy >= threshold
        
        return PromptComparisonResult(
            prompt_name=prompt_name,
            case_id=test_case['case_id'],
            difficulty=test_case['difficulty'],
            scenario_type=test_case['scenario_type'],
            accuracy=metrics.accuracy,
            precision=metrics.precision,
            recall=metrics.recall,
            f1_score=metrics.f1_score,
            confidence_avg=metrics.confidence_avg,
            execution_time=execution_time,
            meets_threshold=meets_threshold,
            threshold=threshold
        )
    
    def evaluate_all_prompts(self, 
                           test_cases: List[Dict], 
                           expected_mappings: Dict[str, List[Dict]],
                           prompt_names: Optional[List[str]] = None) -> List[PromptComparisonResult]:
        """Evaluate all specified prompts on all test cases."""
        
        # Get available prompts if not specified
        if prompt_names is None:
            temp_agent = ColumnMappingAgent()
            prompt_names = temp_agent.get_available_prompts()
        
        if not prompt_names:
            raise ValueError("No prompts available for evaluation")
        
        results = []
        total_evaluations = len(prompt_names) * len(test_cases)
        current_eval = 0
        
        print(f"Starting evaluation of {len(prompt_names)} prompts on {len(test_cases)} test cases...")
        print(f"Total evaluations: {total_evaluations}")
        print()
        
        for prompt_name in prompt_names:
            print(f"Evaluating prompt: {prompt_name}")
            print("-" * 50)
            
            for test_case in test_cases:
                case_id = test_case['case_id']
                current_eval += 1
                
                if case_id in expected_mappings:
                    try:
                        print(f"  [{current_eval}/{total_evaluations}] Case: {case_id}", end=" ... ")
                        
                        result = self.evaluate_single_prompt_case(
                            prompt_name, test_case, expected_mappings[case_id]
                        )
                        results.append(result)
                        
                        print(f"Accuracy: {result.accuracy:.3f}, Time: {result.execution_time:.2f}s")
                        
                    except Exception as e:
                        print(f"ERROR: {e}")
                        # Continue with other cases
                        continue
                else:
                    print(f"  [{current_eval}/{total_evaluations}] Case: {case_id} - No expected mappings")
            
            print()
        
        self.results = results
        return results
    
    async def evaluate_with_langchain(self,
                                    test_cases: List[Dict],
                                    expected_mappings: Dict[str, List[Dict]],
                                    prompt_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Evaluate using LangChain's evaluation framework for comparison."""
        
        if prompt_names is None:
            temp_agent = ColumnMappingAgent()
            prompt_names = temp_agent.get_available_prompts()
        
        langchain_results = {}
        
        for prompt_name in prompt_names:
            print(f"Running LangChain evaluation for prompt: {prompt_name}")
            
            # Create agent and evaluator for this prompt
            agent = ColumnMappingAgent(prompt_name=prompt_name)
            langchain_evaluator = LangChainEvaluator(agent, self.data_loader)
            
            # Run evaluation
            results = await langchain_evaluator.evaluate_all_cases(test_cases, expected_mappings)
            
            # Store results
            langchain_results[prompt_name] = {
                'results': results,
                'summary': langchain_evaluator.generate_langchain_summary_report()
            }
        
        return langchain_results
    
    def generate_comparison_report(self) -> Dict[str, Any]:
        """Generate a comprehensive comparison report across all prompts."""
        if not self.results:
            return {}
        
        df = pd.DataFrame([vars(r) for r in self.results])
        
        # Overall performance by prompt
        prompt_performance = df.groupby('prompt_name').agg({
            'accuracy': ['mean', 'std', 'min', 'max'],
            'precision': 'mean',
            'recall': 'mean',
            'f1_score': 'mean',
            'confidence_avg': 'mean',
            'execution_time': ['mean', 'std'],
            'meets_threshold': ['sum', 'count']
        }).round(3)
        
        # Calculate pass rates
        prompt_pass_rates = df.groupby('prompt_name').apply(
            lambda x: (x['meets_threshold'].sum() / len(x)) * 100
        ).round(1)
        
        # Performance by difficulty level
        difficulty_performance = df.groupby(['prompt_name', 'difficulty']).agg({
            'accuracy': 'mean',
            'f1_score': 'mean'
        }).round(3)
        
        # Performance by scenario type
        scenario_performance = df.groupby(['prompt_name', 'scenario_type']).agg({
            'accuracy': 'mean',
            'confidence_avg': 'mean'
        }).round(3)
        
        # Best performing prompt overall
        prompt_averages = df.groupby('prompt_name')['accuracy'].mean()
        best_prompt = prompt_averages.idxmax()
        best_accuracy = prompt_averages.max()
        
        # Fastest prompt
        prompt_speeds = df.groupby('prompt_name')['execution_time'].mean()
        fastest_prompt = prompt_speeds.idxmin()
        fastest_time = prompt_speeds.min()
        
        # Statistical significance tests (simplified)
        prompt_groups = df.groupby('prompt_name')['accuracy'].apply(list).to_dict()
        
        return {
            'summary': {
                'total_evaluations': len(self.results),
                'prompts_tested': df['prompt_name'].nunique(),
                'test_cases': df['case_id'].nunique(),
                'best_prompt': best_prompt,
                'best_accuracy': best_accuracy,
                'fastest_prompt': fastest_prompt,
                'fastest_time': fastest_time
            },
            'prompt_performance': prompt_performance.to_dict(),
            'prompt_pass_rates': prompt_pass_rates.to_dict(),
            'difficulty_breakdown': difficulty_performance.to_dict(),
            'scenario_breakdown': scenario_performance.to_dict(),
            'detailed_results': [vars(r) for r in self.results],
            'prompt_accuracy_distributions': prompt_groups
        }
    
    def save_results(self, filepath: str = "multi_prompt_evaluation_results.json"):
        """Save evaluation results to JSON file."""
        report = self.generate_comparison_report()
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Multi-prompt evaluation results saved to {filepath}")
    
    def save_detailed_csv(self, filepath: str = "multi_prompt_detailed_results.csv"):
        """Save detailed results as CSV."""
        if not self.results:
            print("No results to save")
            return
        
        df = pd.DataFrame([vars(r) for r in self.results])
        df.to_csv(filepath, index=False)
        print(f"Detailed results saved to {filepath}")
    
    def print_summary(self):
        """Print a summary of the evaluation results."""
        if not self.results:
            print("No results to summarize")
            return
        
        report = self.generate_comparison_report()
        summary = report['summary']
        
        print("=" * 70)
        print("MULTI-PROMPT EVALUATION SUMMARY")
        print("=" * 70)
        
        print(f"Total Evaluations: {summary['total_evaluations']}")
        print(f"Prompts Tested: {summary['prompts_tested']}")
        print(f"Test Cases: {summary['test_cases']}")
        print()
        
        print(f"🏆 Best Overall Prompt: {summary['best_prompt']}")
        print(f"   Best Accuracy: {summary['best_accuracy']:.3f}")
        print()
        
        print(f"⚡ Fastest Prompt: {summary['fastest_prompt']}")
        print(f"   Average Time: {summary['fastest_time']:.2f}s")
        print()
        
        # Detailed prompt performance
        df = pd.DataFrame([vars(r) for r in self.results])
        
        print("PROMPT PERFORMANCE COMPARISON:")
        print("-" * 50)
        
        for prompt_name in df['prompt_name'].unique():
            prompt_data = df[df['prompt_name'] == prompt_name]
            avg_accuracy = prompt_data['accuracy'].mean()
            avg_time = prompt_data['execution_time'].mean()
            pass_rate = (prompt_data['meets_threshold'].sum() / len(prompt_data)) * 100
            
            print(f"{prompt_name}:")
            print(f"  Accuracy: {avg_accuracy:.3f}")
            print(f"  Pass Rate: {pass_rate:.1f}%")
            print(f"  Avg Time: {avg_time:.2f}s")
            print()
        
        print("=" * 70)
    
    def generate_prompt_recommendations(self) -> Dict[str, str]:
        """Generate recommendations for prompt selection based on results."""
        if not self.results:
            return {}
        
        df = pd.DataFrame([vars(r) for r in self.results])
        
        # Overall best
        overall_best = df.groupby('prompt_name')['accuracy'].mean().idxmax()
        
        # Best for different difficulties
        difficulty_best = {}
        for difficulty in df['difficulty'].unique():
            difficulty_data = df[df['difficulty'] == difficulty]
            if not difficulty_data.empty:
                best_for_diff = difficulty_data.groupby('prompt_name')['accuracy'].mean().idxmax()
                difficulty_best[difficulty] = best_for_diff
        
        # Fastest
        fastest = df.groupby('prompt_name')['execution_time'].mean().idxmin()
        
        # Most consistent (lowest std)
        consistency = df.groupby('prompt_name')['accuracy'].std()
        most_consistent = consistency.idxmin()
        
        return {
            'overall_best': overall_best,
            'fastest': fastest,
            'most_consistent': most_consistent,
            'best_by_difficulty': difficulty_best
        } 