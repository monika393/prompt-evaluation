"""
Metrics calculation utilities for column mapping evaluation.
"""

import numpy as np
from typing import Dict, List, Set, Tuple
from dataclasses import dataclass


@dataclass
class MappingMetrics:
    """Container for mapping evaluation metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    confidence_avg: float
    total_expected: int
    total_predicted: int


class MetricsCalculator:
    """Calculates various metrics for column mapping evaluation."""
    
    @staticmethod
    def calculate_mapping_metrics(predicted_mappings: List[Dict], 
                                expected_mappings: List[Dict]) -> MappingMetrics:
        """Calculate comprehensive metrics for a single test case."""
        
        # Convert to sets for easier comparison
        predicted_pairs = set()
        expected_pairs = set()
        
        for mapping in predicted_mappings:
            predicted_pairs.add((mapping['source_column'], mapping['target_column']))
        
        for mapping in expected_mappings:
            if mapping['is_correct_mapping'] == 1:
                expected_pairs.add((mapping['source_column'], mapping['target_column']))
        
        # Calculate confusion matrix components
        true_positives = len(predicted_pairs.intersection(expected_pairs))
        false_positives = len(predicted_pairs - expected_pairs)
        false_negatives = len(expected_pairs - predicted_pairs)
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = true_positives / len(expected_pairs) if len(expected_pairs) > 0 else 0
        
        # Confidence metrics
        confidence_scores = [m.get('confidence_score', 0.0) for m in predicted_mappings]
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0
        
        return MappingMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            confidence_avg=avg_confidence,
            total_expected=len(expected_pairs),
            total_predicted=len(predicted_pairs)
        )
    
    @staticmethod
    def calculate_threshold_metrics(results: List[MappingMetrics], 
                                  thresholds: List[float]) -> Dict[str, float]:
        """Calculate metrics based on accuracy thresholds."""
        if not results:
            return {}
        
        threshold_results = {}
        
        for threshold in thresholds:
            passing_cases = sum(1 for result in results if result.accuracy >= threshold)
            pass_rate = (passing_cases / len(results)) * 100
            threshold_results[f"threshold_{threshold}"] = pass_rate
        
        return threshold_results
    
    @staticmethod
    def calculate_confidence_calibration(results: List[MappingMetrics]) -> Dict[str, float]:
        """Calculate confidence calibration metrics."""
        if not results:
            return {}
        
        # Correlation between confidence and accuracy
        confidences = [r.confidence_avg for r in results]
        accuracies = [r.accuracy for r in results]
        
        if len(confidences) > 1:
            correlation = np.corrcoef(confidences, accuracies)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
        else:
            correlation = 0.0
        
        # Mean absolute calibration error
        calibration_errors = [abs(r.confidence_avg - r.accuracy) for r in results]
        mean_calibration_error = np.mean(calibration_errors)
        
        return {
            'confidence_accuracy_correlation': correlation,
            'mean_calibration_error': mean_calibration_error,
            'avg_confidence': np.mean(confidences),
            'avg_accuracy': np.mean(accuracies)
        }
    
    @staticmethod
    def calculate_difficulty_breakdown(results: List[Dict]) -> Dict[str, Dict[str, float]]:
        """Calculate metrics breakdown by difficulty level."""
        difficulty_groups = {}
        
        for result in results:
            difficulty = result.get('difficulty', 'unknown')
            if difficulty not in difficulty_groups:
                difficulty_groups[difficulty] = []
            difficulty_groups[difficulty].append(result)
        
        breakdown = {}
        for difficulty, group_results in difficulty_groups.items():
            metrics = [r for r in group_results if hasattr(r, 'accuracy')]
            if metrics:
                breakdown[difficulty] = {
                    'count': len(group_results),
                    'avg_accuracy': np.mean([r.accuracy for r in metrics]),
                    'avg_precision': np.mean([r.precision for r in metrics]),
                    'avg_recall': np.mean([r.recall for r in metrics]),
                    'avg_f1': np.mean([r.f1_score for r in metrics])
                }
        
        return breakdown
    
    @staticmethod
    def calculate_scenario_breakdown(results: List[Dict]) -> Dict[str, Dict[str, float]]:
        """Calculate metrics breakdown by scenario type."""
        scenario_groups = {}
        
        for result in results:
            scenario = result.get('scenario_type', 'unknown')
            if scenario not in scenario_groups:
                scenario_groups[scenario] = []
            scenario_groups[scenario].append(result)
        
        breakdown = {}
        for scenario, group_results in scenario_groups.items():
            metrics = [r for r in group_results if hasattr(r, 'accuracy')]
            if metrics:
                breakdown[scenario] = {
                    'count': len(group_results),
                    'avg_accuracy': np.mean([r.accuracy for r in metrics]),
                    'avg_confidence': np.mean([r.confidence_avg for r in metrics])
                }
        
        return breakdown
    
    @staticmethod
    def find_best_and_worst_cases(results: List[Dict]) -> Dict[str, Dict]:
        """Find best and worst performing test cases."""
        if not results:
            return {}
        
        # Sort by accuracy
        sorted_results = sorted(results, key=lambda x: getattr(x, 'accuracy', 0), reverse=True)
        
        return {
            'best_cases': sorted_results[:3],  # Top 3
            'worst_cases': sorted_results[-3:],  # Bottom 3
            'median_accuracy': np.median([getattr(r, 'accuracy', 0) for r in results])
        } 