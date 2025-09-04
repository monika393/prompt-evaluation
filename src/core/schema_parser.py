"""
Schema parsing utilities for database schemas.
"""

from typing import Dict, List, Tuple


class SchemaParser:
    """Handles parsing and formatting of database schemas."""
    
    @staticmethod
    def parse_schema_from_test_case(test_case: Dict) -> Tuple[Dict, Dict]:
        """Parse source and target schemas from test case data."""
        source_schema = {
            "table_name": test_case["source_table"],
            "system": test_case["source_system"],
            "columns": test_case["source_columns"].split("|"),
            "types": test_case["source_types"].split("|")
        }
        
        target_schema = {
            "table_name": test_case["target_table"],
            "system": test_case["target_system"],
            "columns": test_case["target_columns"].split("|"),
            "types": test_case["target_types"].split("|")
        }
        
        return source_schema, target_schema
    
    @staticmethod
    def parse_sample_data(sample_string: str, columns: List[str]) -> str:
        """Parse sample data string into readable format."""
        if not sample_string:
            return "No sample data available"
        
        sample_values = sample_string.split("|")
        if len(sample_values) != len(columns):
            return f"Sample data: {sample_string}"
        
        formatted_samples = []
        for col, values in zip(columns, sample_values):
            formatted_samples.append(f"{col}: {values}")
        
        return " | ".join(formatted_samples)
    
    @staticmethod
    def format_schema_for_prompt(schema: Dict) -> str:
        """Format schema information for prompt input."""
        columns_with_types = []
        for col, dtype in zip(schema["columns"], schema["types"]):
            columns_with_types.append(f"{col} ({dtype})")
        
        return f"""
System: {schema['system']}
Table: {schema['table_name']}
Columns: {', '.join(columns_with_types)}
        """.strip()
    
    @staticmethod
    def validate_schema_compatibility(source_schema: Dict, target_schema: Dict) -> Dict[str, List[str]]:
        """Validate compatibility between source and target schemas."""
        issues = {
            'warnings': [],
            'errors': []
        }
        
        # Check for column count mismatch
        source_col_count = len(source_schema['columns'])
        target_col_count = len(target_schema['columns'])
        
        if abs(source_col_count - target_col_count) > source_col_count * 0.5:
            issues['warnings'].append(
                f"Significant column count difference: {source_col_count} vs {target_col_count}"
            )
        
        # Check for type consistency
        source_types = set(source_schema['types'])
        target_types = set(target_schema['types'])
        
        if not source_types.intersection(target_types):
            issues['warnings'].append(
                "No common data types between source and target schemas"
            )
        
        # Validate schema structure
        for schema_name, schema in [("source", source_schema), ("target", target_schema)]:
            if len(schema['columns']) != len(schema['types']):
                issues['errors'].append(
                    f"{schema_name} schema has mismatched columns and types count"
                )
        
        return issues 