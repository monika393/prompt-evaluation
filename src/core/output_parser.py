"""
Output parsing utilities for LLM responses.
"""

import json
import re
from typing import Dict, List
from langchain.schema import BaseOutputParser


class ColumnMappingOutputParser(BaseOutputParser):
    """Parser for extracting column mappings from LLM output."""
    
    def parse(self, text: str) -> List[Dict]:
        """Parse the LLM output to extract column mappings."""
        mappings = []
        
        # Try to extract JSON format first
        json_match = re.search(r'\[.*\]', text, re.DOTALL)
        if json_match:
            try:
                mappings_data = json.loads(json_match.group())
                return self._validate_mappings(mappings_data)
            except json.JSONDecodeError:
                pass
        
        # Fallback to regex parsing for structured text
        mappings = self._parse_structured_text(text)
        
        return self._validate_mappings(mappings)
    
    def _parse_structured_text(self, text: str) -> List[Dict]:
        """Parse structured text format mappings."""
        mappings = []
        lines = text.split('\n')
        
        for line in lines:
            # Look for patterns like "source_col -> target_col (confidence: 0.9)"
            match = re.search(r'([^->]+)\s*->\s*([^(]+)\s*\(confidence:\s*([\d.]+)\)', line.strip())
            if match:
                source_col = match.group(1).strip()
                target_col = match.group(2).strip()
                confidence = float(match.group(3))
                
                mappings.append({
                    "source_column": source_col,
                    "target_column": target_col,
                    "confidence_score": confidence,
                    "mapping_type": "inferred",
                    "transformation_notes": "Parsed from structured text"
                })
        
        return mappings
    
    def _validate_mappings(self, mappings: List[Dict]) -> List[Dict]:
        """Validate and clean mapping data."""
        if not isinstance(mappings, list):
            return []
        
        validated_mappings = []
        
        for mapping in mappings:
            if not isinstance(mapping, dict):
                continue
            
            # Ensure required fields exist
            required_fields = ['source_column', 'target_column']
            if not all(field in mapping for field in required_fields):
                continue
            
            # Clean and validate mapping
            clean_mapping = {
                'source_column': str(mapping['source_column']).strip(),
                'target_column': str(mapping['target_column']).strip(),
                'confidence_score': self._validate_confidence(mapping.get('confidence_score', 0.5)),
                'mapping_type': mapping.get('mapping_type', 'unknown'),
                'transformation_notes': mapping.get('transformation_notes', '')
            }
            
            # Skip empty mappings
            if not clean_mapping['source_column'] or not clean_mapping['target_column']:
                continue
            
            validated_mappings.append(clean_mapping)
        
        return validated_mappings
    
    def _validate_confidence(self, confidence) -> float:
        """Validate and normalize confidence score."""
        try:
            conf = float(confidence)
            return max(0.0, min(1.0, conf))  # Clamp between 0 and 1
        except (ValueError, TypeError):
            return 0.5  # Default confidence


class MappingResultFormatter:
    """Formats mapping results for different output formats."""
    
    @staticmethod
    def format_for_display(mappings: List[Dict]) -> str:
        """Format mappings for human-readable display."""
        if not mappings:
            return "No mappings generated."
        
        output = []
        output.append("Generated Column Mappings:")
        output.append("=" * 40)
        
        for i, mapping in enumerate(mappings, 1):
            output.append(f"{i}. {mapping['source_column']} → {mapping['target_column']}")
            output.append(f"   Confidence: {mapping['confidence_score']:.3f}")
            output.append(f"   Type: {mapping['mapping_type']}")
            if mapping.get('transformation_notes'):
                output.append(f"   Notes: {mapping['transformation_notes']}")
            output.append("")
        
        return "\n".join(output)
    
    @staticmethod
    def format_as_json(mappings: List[Dict], indent: int = 2) -> str:
        """Format mappings as JSON string."""
        return json.dumps(mappings, indent=indent, ensure_ascii=False)
    
    @staticmethod
    def format_as_csv_rows(mappings: List[Dict]) -> List[List[str]]:
        """Format mappings as CSV rows."""
        if not mappings:
            return []
        
        # Header row
        headers = ['source_column', 'target_column', 'confidence_score', 'mapping_type', 'transformation_notes']
        rows = [headers]
        
        # Data rows
        for mapping in mappings:
            row = [
                mapping.get('source_column', ''),
                mapping.get('target_column', ''),
                str(mapping.get('confidence_score', 0.0)),
                mapping.get('mapping_type', ''),
                mapping.get('transformation_notes', '')
            ]
            rows.append(row)
        
        return rows 