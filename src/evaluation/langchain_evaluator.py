"""
LangChain Evaluation Framework for Column Mapping using LangChain's built-in evaluation tools.
This module uses LangChain's evaluation framework with custom evaluators for column mapping tasks.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import asyncio

from langchain.evaluation import EvaluatorType
from langchain.evaluation.criteria import CriteriaEvalChain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.evaluation import load_evaluator

from ..core.mapping_agent import ColumnMappingAgent
from ..core.data_loader import DataLoader
import config


@dataclass
class ColumnMappingExample:
    """Data structure for column mapping examples used in LangChain evaluation."""
    input: str  # Source schema and context
    prediction: str  # Generated mappings
    reference: str  # Expected mappings
    case_id: str
    difficulty: str
    scenario_type: str


class ColumnMappingAccuracyEvaluator:
    """Custom LangChain evaluator for column mapping accuracy."""
    
    def __init__(self, llm: Optional[Any] = None):
        self.llm = llm or ChatOpenAI(
            api_key=config.OPENAI_API_KEY,
            model="gpt-4", 
            temperature=0
        )
        
        # Define evaluation criteria
        self.accuracy_criteria = {
            "accuracy": "Is the column mapping accurate? Consider exact matches, semantic equivalence, and reasonable transformations."
        }
        
        self.completeness_criteria = {
            "completeness": "Are all mappable source columns correctly identified and mapped to appropriate target columns?"
        }
        
        self.confidence_criteria = {
            "confidence_calibration": "Are the confidence scores well-calibrated? High confidence should correlate with correct mappings."
        }
        
        # Initialize LangChain evaluators
        self.accuracy_evaluator = load_evaluator(
            EvaluatorType.CRITERIA,
            criteria=self.accuracy_criteria,
            llm=self.llm
        )
        
        self.completeness_evaluator = load_evaluator(
            EvaluatorType.CRITERIA,
            criteria=self.completeness_criteria,
            llm=self.llm
        )
        
        self.confidence_evaluator = load_evaluator(
            EvaluatorType.CRITERIA,
            criteria=self.confidence_criteria,
            llm=self.llm
        )
    
    async def evaluate_mapping(self, example: ColumnMappingExample) -> Dict[str, Any]:
        """Evaluate a single column mapping using LangChain evaluators."""
        
        # Run evaluations in parallel
        accuracy_result = await self.accuracy_evaluator.aevaluate_strings(
            input=example.input,
            prediction=example.prediction,
            reference=example.reference
        )
        
        completeness_result = await self.completeness_evaluator.aevaluate_strings(
            input=example.input,
            prediction=example.prediction,
            reference=example.reference
        )
        
        confidence_result = await self.confidence_evaluator.aevaluate_strings(
            input=example.input,
            prediction=example.prediction,
            reference=example.reference
        )
        
        return {
            "case_id": example.case_id,
            "difficulty": example.difficulty,
            "scenario_type": example.scenario_type,
            "accuracy_score": accuracy_result["score"],
            "accuracy_reasoning": accuracy_result["reasoning"],
            "completeness_score": completeness_result["score"],
            "completeness_reasoning": completeness_result["reasoning"],
            "confidence_score": confidence_result["score"],
            "confidence_reasoning": confidence_result["reasoning"],
            "overall_score": (accuracy_result["score"] + completeness_result["score"] + confidence_result["score"]) / 3
        }


class LangChainEvaluator:
    """Main evaluator using LangChain's evaluation framework."""
    
    def __init__(self, agent: ColumnMappingAgent, data_loader: DataLoader):
        """Initialize evaluator with mapping agent and data loader."""
        self.agent = agent
        self.data_loader = data_loader
        self.evaluator = ColumnMappingAccuracyEvaluator()
        self.results = []
    
    def prepare_evaluation_example(self, 
                                 test_case: Dict, 
                                 predicted_mappings: List[Dict],
                                 expected_mappings: List[Dict]) -> ColumnMappingExample:
        """Prepare data for LangChain evaluation."""
        
        # Format input (source schema and context)
        source_cols = test_case['source_columns'].split('|')
        target_cols = test_case['target_columns'].split('|')
        
        input_text = f"""
Source System: {test_case['source_system']}
Source Table: {test_case['source_table']}
Source Columns: {', '.join(source_cols)}
Source Types: {test_case['source_types']}

Target System: {test_case['target_system']}
Target Table: {test_case['target_table']}
Target Columns: {', '.join(target_cols)}
Target Types: {test_case['target_types']}

Scenario: {test_case['description']}
        """.strip()
        
        # Format prediction (generated mappings)
        prediction_text = "Generated Mappings:\n"
        for mapping in predicted_mappings:
            prediction_text += f"- {mapping['source_column']} → {mapping['target_column']} "
            prediction_text += f"(confidence: {mapping.get('confidence_score', 'N/A')}, "
            prediction_text += f"type: {mapping.get('mapping_type', 'N/A')})\n"
        
        # Format reference (expected mappings)
        reference_text = "Expected Mappings:\n"
        for mapping in expected_mappings:
            if mapping['is_correct_mapping'] == 1:
                reference_text += f"- {mapping['source_column']} → {mapping['target_column']} "
                reference_text += f"(confidence: {mapping['confidence_score']}, "
                reference_text += f"type: {mapping['mapping_type']})\n"
        
        return ColumnMappingExample(
            input=input_text,
            prediction=prediction_text,
            reference=reference_text,
            case_id=test_case['case_id'],
            difficulty=test_case['difficulty'],
            scenario_type=test_case['scenario_type']
        )
    
    async def evaluate_test_case(self, 
                               test_case: Dict, 
                               expected_mappings: List[Dict]) -> Dict[str, Any]:
        """Evaluate a single test case using LangChain evaluation."""
        
        # Generate predictions
        predicted_mappings = self.agent.map_columns(test_case)
        
        # Prepare evaluation example
        example = self.prepare_evaluation_example(test_case, predicted_mappings, expected_mappings)
        
        # Run LangChain evaluation
        result = await self.evaluator.evaluate_mapping(example)
        
        # Add traditional metrics for comparison
        traditional_metrics = self.calculate_traditional_metrics(predicted_mappings, expected_mappings)
        result.update(traditional_metrics)
        
        return result
    
    def calculate_traditional_metrics(self, 
                                    predicted_mappings: List[Dict], 
                                    expected_mappings: List[Dict]) -> Dict[str, float]:
        """Calculate traditional metrics for comparison."""
        
        predicted_pairs = set()
        expected_pairs = set()
        
        for mapping in predicted_mappings:
            predicted_pairs.add((mapping['source_column'], mapping['target_column']))
        
        for mapping in expected_mappings:
            if mapping['is_correct_mapping'] == 1:
                expected_pairs.add((mapping['source_column'], mapping['target_column']))
        
        # Calculate metrics
        true_positives = len(predicted_pairs.intersection(expected_pairs))
        false_positives = len(predicted_pairs - expected_pairs)
        false_negatives = len(expected_pairs - predicted_pairs)
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        exact_accuracy = true_positives / len(expected_pairs) if len(expected_pairs) > 0 else 0
        
        return {
            "traditional_precision": precision,
            "traditional_recall": recall,
            "traditional_f1": f1,
            "traditional_accuracy": exact_accuracy,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives
        }
    
    async def evaluate_all_cases(self, 
                               test_cases: List[Dict], 
                               expected_mappings: Dict[str, List[Dict]]) -> List[Dict[str, Any]]:
        """Evaluate all test cases using LangChain evaluation framework."""
        
        results = []
        
        for test_case in test_cases:
            case_id = test_case['case_id']
            print(f"Evaluating case: {case_id}")
            
            if case_id in expected_mappings:
                try:
                    result = await self.evaluate_test_case(test_case, expected_mappings[case_id])
                    results.append(result)
                    print(f"  LangChain Overall Score: {result['overall_score']:.3f}")
                    print(f"  Traditional Accuracy: {result['traditional_accuracy']:.3f}")
                except Exception as e:
                    print(f"  Error evaluating case {case_id}: {e}")
            else:
                print(f"  No expected mappings found for case {case_id}")
        
        self.results = results
        return results
    
    def generate_langchain_summary_report(self) -> Dict[str, Any]:
        """Generate summary report using LangChain evaluation results."""
        if not self.results:
            return {}
        
        df = pd.DataFrame(self.results)
        
        # LangChain evaluation metrics
        langchain_metrics = {
            "overall_score": df['overall_score'].mean(),
            "accuracy_score": df['accuracy_score'].mean(),
            "completeness_score": df['completeness_score'].mean(),
            "confidence_score": df['confidence_score'].mean(),
        }
        
        # Traditional metrics for comparison
        traditional_metrics = {
            "traditional_accuracy": df['traditional_accuracy'].mean(),
            "traditional_precision": df['traditional_precision'].mean(),
            "traditional_recall": df['traditional_recall'].mean(),
            "traditional_f1": df['traditional_f1'].mean(),
        }
        
        # Difficulty breakdown
        difficulty_breakdown = df.groupby('difficulty').agg({
            'overall_score': ['mean', 'std'],
            'accuracy_score': 'mean',
            'traditional_accuracy': 'mean'
        }).round(3)
        
        # Scenario breakdown
        scenario_breakdown = df.groupby('scenario_type').agg({
            'overall_score': 'mean',
            'accuracy_score': 'mean',
            'completeness_score': 'mean'
        }).round(3)
        
        return {
            "langchain_metrics": langchain_metrics,
            "traditional_metrics": traditional_metrics,
            "difficulty_breakdown": difficulty_breakdown.to_dict(),
            "scenario_breakdown": scenario_breakdown.to_dict(),
            "detailed_results": self.results,
            "total_cases": len(self.results),
            "agent_info": self.agent.get_agent_info()
        }
    
    def save_results(self, filepath: str):
        """Save detailed results to JSON."""
        report = self.generate_langchain_summary_report()
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"LangChain evaluation results saved to {filepath}")
    
    def print_summary(self):
        """Print a summary of the LangChain evaluation results."""
        if not self.results:
            print("No results to summarize")
            return
        
        report = self.generate_langchain_summary_report()
        
        print("=" * 70)
        print("LANGCHAIN EVALUATION SUMMARY")
        print("=" * 70)
        print(f"Agent: {report['agent_info']['current_prompt']}")
        print(f"Total Cases: {report['total_cases']}")
        print()
        
        langchain_metrics = report['langchain_metrics']
        traditional_metrics = report['traditional_metrics']
        
        print("LANGCHAIN EVALUATION METRICS:")
        print(f"  Overall Score: {langchain_metrics['overall_score']:.3f}")
        print(f"  Accuracy Score: {langchain_metrics['accuracy_score']:.3f}")
        print(f"  Completeness Score: {langchain_metrics['completeness_score']:.3f}")
        print(f"  Confidence Score: {langchain_metrics['confidence_score']:.3f}")
        print()
        
        print("TRADITIONAL METRICS (for comparison):")
        print(f"  Accuracy: {traditional_metrics['traditional_accuracy']:.3f}")
        print(f"  Precision: {traditional_metrics['traditional_precision']:.3f}")
        print(f"  Recall: {traditional_metrics['traditional_recall']:.3f}")
        print(f"  F1 Score: {traditional_metrics['traditional_f1']:.3f}")
        print("=" * 70)


 