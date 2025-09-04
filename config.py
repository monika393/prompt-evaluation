"""
Configuration settings for the LangChain CSV Mapping Evaluator.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0"))

# File Paths
TEST_CASES_FILE = "csv/csv_mapping_test_cases.csv"
EXPECTED_MAPPINGS_FILE = "csv/expected_mappings.csv"

# Evaluation Settings
DEFAULT_BATCH_SIZE = 5  # Process test cases in batches to manage API rate limits
CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence score for mappings

# Output Settings
RESULTS_DIR = "results"
PLOTS_DIR = "plots"

# Ensure output directories exist
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True) 