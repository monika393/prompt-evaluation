"""
Main evaluator for column mapping performance assessment.
"""

import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass

from ..core.mapping_agent import ColumnMappingAgent
from ..core.data_loader import DataLoader
from .metrics import MetricsCalculator, MappingMetrics


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    case_id: str
    difficulty: str
    scenario_type: str
    metrics: MappingMetrics
    meets_threshold: bool
    threshold: float


class Evaluator:
    """Main evaluator for column mapping performance."""
    
    def __init__(self, agent: ColumnMappingAgent, data_loader: DataLoader):
        """Initialize evaluator with mapping agent and data loader."""
        self.agent = agent
        self.data_loader = data_loader
        self.metrics_calculator = MetricsCalculator()
        self.results = []
    
    def evaluate_single_case(self, test_case: Dict, expected_mappings: List[Dict]) -> EvaluationResult:
        """Evaluate a single test case."""
        
        # Generate predictions using the agent
        predicted_mappings = self.agent.map_columns(test_case)
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_mapping_metrics(
            predicted_mappings, expected_mappings
        )
        
        # Check threshold
        threshold = float(test_case['min_accuracy_threshold'])
        meets_threshold = metrics.accuracy >= threshold
        
        return EvaluationResult(
            case_id=test_case['case_id'],
            difficulty=test_case['difficulty'],
            scenario_type=test_case['scenario_type'],
            metrics=metrics,
            meets_threshold=meets_threshold,
            threshold=threshold
        )
    
    def evaluate_all_cases(self, test_cases: List[Dict], 
                          expected_mappings: Dict[str, List[Dict]]) -> List[EvaluationResult]:
        """Evaluate all test cases."""
        results = []
        
        for test_case in test_cases:
            case_id = test_case['case_id']
            print(f"Evaluating case: {case_id}")
            
            if case_id in expected_mappings:
                try:
                    result = self.evaluate_single_case(test_case, expected_mappings[case_id])
                    results.append(result)
                    print(f"  Accuracy: {result.metrics.accuracy:.3f}, Meets Threshold: {result.meets_threshold}")
                except Exception as e:
                    print(f"  Error evaluating case {case_id}: {e}")
            else:
                print(f"  No expected mappings found for case {case_id}")
        
        self.results = results
        return results
    
    def generate_summary_report(self) -> Dict:
        """Generate a comprehensive summary report."""
        if not self.results:
            return {"error": "No results to summarize"}
        
        # Convert results to metrics for analysis
        metrics_list = [r.metrics for r in self.results]
        
        # Overall metrics
        overall_accuracy = sum(m.accuracy for m in metrics_list) / len(metrics_list)
        overall_precision = sum(m.precision for m in metrics_list) / len(metrics_list)
        overall_recall = sum(m.recall for m in metrics_list) / len(metrics_list)
        overall_f1 = sum(m.f1_score for m in metrics_list) / len(metrics_list)
        
        # Threshold analysis
        threshold_pass_rate = (sum(1 for r in self.results if r.meets_threshold) / len(self.results)) * 100
        
        # Difficulty breakdown
        difficulty_breakdown = self.metrics_calculator.calculate_difficulty_breakdown(
            [vars(r) for r in self.results]
        )
        
        # Scenario breakdown
        scenario_breakdown = self.metrics_calculator.calculate_scenario_breakdown(
            [vars(r) for r in self.results]
        )
        
        # Confidence calibration
        calibration_metrics = self.metrics_calculator.calculate_confidence_calibration(metrics_list)
        
        return {
            'overall_metrics': {
                'accuracy': overall_accuracy,
                'precision': overall_precision,
                'recall': overall_recall,
                'f1_score': overall_f1,
                'total_cases': len(self.results),
                'threshold_pass_rate': threshold_pass_rate
            },
            'difficulty_breakdown': difficulty_breakdown,
            'scenario_breakdown': scenario_breakdown,
            'calibration_metrics': calibration_metrics,
            'agent_info': self.agent.get_agent_info(),
            'detailed_results': [vars(r) for r in self.results]
        }
    
    def save_results(self, filepath: str):
        """Save detailed results to CSV."""
        if not self.results:
            print("No results to save")
            return
        
        # Flatten results for CSV
        flattened_results = []
        for result in self.results:
            flattened = {
                'case_id': result.case_id,
                'difficulty': result.difficulty,
                'scenario_type': result.scenario_type,
                'accuracy': result.metrics.accuracy,
                'precision': result.metrics.precision,
                'recall': result.metrics.recall,
                'f1_score': result.metrics.f1_score,
                'confidence_avg': result.metrics.confidence_avg,
                'true_positives': result.metrics.true_positives,
                'false_positives': result.metrics.false_positives,
                'false_negatives': result.metrics.false_negatives,
                'meets_threshold': result.meets_threshold,
                'threshold': result.threshold
            }
            flattened_results.append(flattened)
        
        df = pd.DataFrame(flattened_results)
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")
    
    def print_summary(self):
        """Print a formatted summary of results."""
        if not self.results:
            print("No results to summarize")
            return
        
        report = self.generate_summary_report()
        overall = report['overall_metrics']
        
        print("=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Agent: {report['agent_info']['current_prompt']}")
        print(f"Total Cases: {overall['total_cases']}")
        print()
        print("OVERALL PERFORMANCE:")
        print(f"  Accuracy: {overall['accuracy']:.3f}")
        print(f"  Precision: {overall['precision']:.3f}")
        print(f"  Recall: {overall['recall']:.3f}")
        print(f"  F1 Score: {overall['f1_score']:.3f}")
        print(f"  Threshold Pass Rate: {overall['threshold_pass_rate']:.1f}%")
        print()
        
        # Print difficulty breakdown
        if 'difficulty_breakdown' in report:
            print("DIFFICULTY BREAKDOWN:")
            for difficulty, stats in report['difficulty_breakdown'].items():
                print(f"  {difficulty.upper()}: {stats['avg_accuracy']:.3f} avg accuracy ({stats['count']} cases)")
        
        print("=" * 60) 