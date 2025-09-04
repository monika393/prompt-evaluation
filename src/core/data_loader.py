"""
Data loading utilities for test cases and expected mappings.
"""

import pandas as pd
from typing import Dict, List
from pathlib import Path


class DataLoader:
    """Handles loading and validation of test data files."""
    
    def __init__(self, base_path: str = "."):
        """Initialize data loader with base path."""
        self.base_path = Path(base_path)
    
    def load_test_cases(self, filepath: str) -> List[Dict]:
        """Load test cases from CSV file."""
        file_path = self.base_path / filepath
        
        if not file_path.exists():
            raise FileNotFoundError(f"Test cases file not found: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            test_cases = df.to_dict('records')
            
            # Validate required columns
            required_columns = [
                'case_id', 'difficulty', 'scenario_type', 'description',
                'source_columns', 'target_columns', 'min_accuracy_threshold'
            ]
            
            if test_cases:
                missing_columns = [col for col in required_columns if col not in test_cases[0]]
                if missing_columns:
                    raise ValueError(f"Missing required columns: {missing_columns}")
            
            print(f"Loaded {len(test_cases)} test cases from {filepath}")
            return test_cases
            
        except Exception as e:
            raise RuntimeError(f"Error loading test cases from {filepath}: {e}")
    
    def load_expected_mappings(self, filepath: str) -> Dict[str, List[Dict]]:
        """Load expected mappings from CSV file."""
        file_path = self.base_path / filepath
        
        if not file_path.exists():
            raise FileNotFoundError(f"Expected mappings file not found: {file_path}")
        
        try:
            df = pd.read_csv(filepath)
            expected = {}
            
            # Validate required columns
            required_columns = [
                'case_id', 'source_column', 'target_column', 
                'confidence_score', 'is_correct_mapping'
            ]
            
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Group by case_id
            for case_id in df['case_id'].unique():
                case_mappings = df[df['case_id'] == case_id].to_dict('records')
                expected[case_id] = case_mappings
            
            print(f"Loaded expected mappings for {len(expected)} cases from {filepath}")
            return expected
            
        except Exception as e:
            raise RuntimeError(f"Error loading expected mappings from {filepath}: {e}")
    
    def validate_data_consistency(self, test_cases: List[Dict], expected_mappings: Dict[str, List[Dict]]) -> Dict[str, List[str]]:
        """Validate consistency between test cases and expected mappings."""
        issues = {
            'missing_mappings': [],
            'extra_mappings': [],
            'inconsistent_columns': []
        }
        
        test_case_ids = {case['case_id'] for case in test_cases}
        mapping_case_ids = set(expected_mappings.keys())
        
        # Find missing and extra mappings
        issues['missing_mappings'] = list(test_case_ids - mapping_case_ids)
        issues['extra_mappings'] = list(mapping_case_ids - test_case_ids)
        
        # Check column consistency
        for case in test_cases:
            case_id = case['case_id']
            if case_id in expected_mappings:
                source_columns = set(case['source_columns'].split('|'))
                target_columns = set(case['target_columns'].split('|'))
                
                mapped_sources = {m['source_column'] for m in expected_mappings[case_id] if m['is_correct_mapping'] == 1}
                mapped_targets = {m['target_column'] for m in expected_mappings[case_id] if m['is_correct_mapping'] == 1}
                
                # Check for mappings referencing non-existent columns
                invalid_sources = mapped_sources - source_columns
                invalid_targets = mapped_targets - target_columns
                
                if invalid_sources or invalid_targets:
                    issues['inconsistent_columns'].append({
                        'case_id': case_id,
                        'invalid_sources': list(invalid_sources),
                        'invalid_targets': list(invalid_targets)
                    })
        
        return issues
    
    def get_data_summary(self, test_cases: List[Dict], expected_mappings: Dict[str, List[Dict]]) -> Dict:
        """Generate summary statistics about the loaded data."""
        if not test_cases:
            return {"error": "No test cases loaded"}
        
        # Test case statistics
        difficulty_counts = {}
        scenario_counts = {}
        
        for case in test_cases:
            diff = case['difficulty']
            scenario = case['scenario_type']
            
            difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
        
        # Expected mapping statistics
        total_mappings = sum(len(mappings) for mappings in expected_mappings.values())
        correct_mappings = sum(
            len([m for m in mappings if m['is_correct_mapping'] == 1])
            for mappings in expected_mappings.values()
        )
        
        return {
            'test_cases': {
                'total': len(test_cases),
                'by_difficulty': difficulty_counts,
                'by_scenario': scenario_counts
            },
            'expected_mappings': {
                'total_cases': len(expected_mappings),
                'total_mappings': total_mappings,
                'correct_mappings': correct_mappings
            }
        } 