# LangChain CSV Column Mapping Evaluator

A comprehensive evaluation framework for testing and improving CSV column mapping prompts using [LangChain's evaluation capabilities](https://python.langchain.com/docs/concepts/evaluation/). This repository provides tools to systematically evaluate prompt performance, identify failure patterns, and iteratively improve prompts for better accuracy in data migration scenarios.

## 🎯 Purpose

This repository addresses a critical challenge in data migration: **automatically mapping columns between different CSV schemas** when migrating data from one system to another. During system migrations, table names, column names, and data types often change, making manual mapping time-consuming and error-prone.

### Key Use Cases:
- **Data Migration**: Mapping columns between legacy and modern systems
- **System Integration**: Aligning schemas between different databases
- **Data Transformation**: Handling schema evolution in data pipelines
- **ETL Processes**: Automated column mapping in extract-transform-load workflows

## 🏗️ Architecture

The repository is organized into a modular, maintainable structure:

```
langchain-evaluator/
├── src/                          # Source code modules
│   ├── core/                     # Core functionality
│   │   ├── data_loader.py        # CSV data loading and validation
│   │   ├── schema_parser.py      # Schema parsing and formatting
│   │   ├── mapping_agent.py      # LLM-based column mapping agent
│   │   └── output_parser.py      # LLM output parsing
│   ├── evaluation/               # Evaluation frameworks
│   │   ├── metrics.py            # Traditional metrics calculation
│   │   ├── evaluator.py          # Main evaluation orchestrator
│   │   ├── langchain_evaluator.py # LangChain criteria-based evaluation
│   │   └── multi_prompt_evaluator.py # Multi-prompt comparison
│   ├── utils/                    # Utility modules
│   │   └── prompt_manager.py     # Prompt template management
│   └── prompts/                  # Prompt templates
│       ├── detailed_mapping_prompt.txt
│       ├── concise_mapping_prompt.txt
│       └── step_by_step_prompt.txt
├── csv/                          # Test data
│   ├── csv_mapping_test_cases.csv
│   └── expected_mappings.csv
├── simple_demo.py                # Main evaluation demo
├── debug_cases.py                # Debugging and analysis tool
├── test_setup.py                 # Setup verification
├── config.py                     # Configuration management
└── requirements.txt              # Dependencies
```

## 📊 Evaluation Methodology

### LangChain Evaluation Framework

Following [LangChain's evaluation concepts](https://python.langchain.com/docs/concepts/evaluation/), we implement a comprehensive evaluation system that:

> "Evaluation is the process of assessing the performance and effectiveness of your LLM-powered applications. It involves testing the model's responses against a set of predefined criteria or benchmarks to ensure it meets the desired quality standards and fulfills the intended purpose."

Our evaluation framework leverages LangChain's built-in capabilities to:

- **Define evaluation criteria** for column mapping accuracy and completeness
- **Run systematic evaluations** against our curated dataset of 22 test cases
- **Track results over time** to measure prompt improvement iterations
- **Provide actionable insights** for prompt engineering optimization

### Dual Evaluation Approach

We use a **dual evaluation framework** combining traditional metrics with LangChain's semantic evaluation:

#### 1. **Traditional Metrics** (Exact Matching)
- **Accuracy**: Percentage of correctly predicted source-target column pairs
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

#### 2. **LangChain Criteria-Based Evaluation** (Semantic Assessment)
- **Overall Score**: Comprehensive assessment of mapping quality using LLM-based evaluation
- **Accuracy Score**: Semantic correctness of column mappings
- **Completeness Score**: Coverage of expected mappings
- **Confidence Calibration**: Alignment between confidence scores and actual correctness

### Test Case Categories

Our evaluation covers **22 diverse test scenarios** across difficulty levels:

- **Easy (4 cases)**: Direct column name matches, simple transformations
- **Medium (8 cases)**: Minor naming variations, basic data type changes
- **Difficult (6 cases)**: Complex transformations, domain-specific terminology
- **Extreme (4 cases)**: Multi-language support, legacy system migrations, AI-generated schemas

### Scenario Types

- **Direct Mapping**: One-to-one column correspondence
- **Column Split**: Single source column → multiple target columns
- **Column Merge**: Multiple source columns → single target column
- **Calculated Fields**: Derived or computed target columns
- **Domain Context**: Industry-specific terminology and conventions
- **Data Type Changes**: Type transformations (string → integer, etc.)
- **Multi-language**: Internationalization and localization
- **Legacy Migration**: Mainframe and legacy system formats
- **AI-Generated**: Machine-generated schema variations

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd langchain-evaluator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Copy environment template
cp env_template.txt .env

# Edit .env file with your OpenAI API key
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
OPENAI_TEMPERATURE=0.1
```

### 3. Verify Setup

```bash
python test_setup.py
```

### 4. Run Evaluation

```bash
# Run comprehensive evaluation of all prompts
python simple_demo.py
```

## 🔧 Usage Guide

### Main Evaluation Demo

The `simple_demo.py` script provides comprehensive evaluation of all prompt templates:

```bash
python simple_demo.py
```

**What it does:**
1. Loads all test cases and expected mappings
2. Tests each prompt template on all 22 test cases
3. Calculates both traditional and LangChain evaluation metrics
4. Generates detailed performance comparison
5. Shows failed cases with analysis
6. Provides recommendations for prompt selection

**Output includes:**
- LangChain evaluation scores (overall, accuracy, completeness)
- Traditional metrics (accuracy, precision, recall, F1-score)
- Failed case analysis with predicted vs expected mappings
- Best prompt recommendations

### Debugging and Analysis Tool

The `debug_cases.py` script provides deep analysis capabilities for iterative prompt improvement:

#### Interactive Mode (Recommended)
```bash
python debug_cases.py
```

**Interactive menu options:**
1. **Analyze specific case** - Deep dive into individual test cases
2. **Compare prompts** - Test all prompts on a difficult case
3. **Identify patterns** - Find common failure patterns across all cases
4. **Get suggestions** - Receive specific prompt improvement recommendations
5. **List difficult cases** - Browse challenging test cases
6. **Exit** - End the session

#### Command-Line Mode
```bash
# Analyze a specific case in detail
python debug_cases.py analyze CASE_ID [PROMPT_NAME]

# Compare all prompts on a specific case
python debug_cases.py compare CASE_ID

# Identify common failure patterns
python debug_cases.py patterns

# Get improvement suggestions for a case
python debug_cases.py suggest CASE_ID
```

## 🔄 Iterative Prompt Improvement Workflow

### Step 1: Baseline Evaluation
```bash
python simple_demo.py
```
- Run initial evaluation to establish baseline performance
- Identify which prompts perform best overall
- Note cases with low accuracy scores

### Step 2: Analyze Difficult Cases
```bash
python debug_cases.py
# Select option 1: Analyze a specific case in detail
# Enter case ID: DIFFICULT_001
```
- Deep dive into specific failure cases
- Understand why mappings are incorrect
- Identify patterns in prediction errors

### Step 3: Compare Prompt Performance
```bash
python debug_cases.py
# Select option 2: Compare prompts on a difficult case
# Enter case ID: DIFFICULT_001
```
- Test all prompts on the same difficult case
- Identify which prompt works best for specific scenarios
- Learn from successful prompt strategies

### Step 4: Identify Common Patterns
```bash
python debug_cases.py
# Select option 3: Identify common failure patterns
```
- Find systematic issues across multiple cases
- Categorize failures by type (schema mismatch, domain-specific, etc.)
- Prioritize improvement areas

### Step 5: Get Improvement Suggestions
```bash
python debug_cases.py
# Select option 4: Get improvement suggestions for a case
# Enter case ID: DIFFICULT_001
```
- Receive specific, actionable recommendations
- Get concrete examples of prompt additions
- Understand what guidance to add to prompts

### Step 6: Implement Improvements
- Edit prompt templates in `src/prompts/`
- Add domain-specific guidance
- Include examples for complex transformations
- Test improvements on specific cases

### Step 7: Re-evaluate and Iterate
```bash
python simple_demo.py
```
- Run evaluation again to measure improvements
- Compare new scores with baseline
- Identify remaining problem areas
- Repeat the cycle for continuous improvement

## 📈 Understanding Evaluation Results

### LangChain Evaluation Scores

- **Overall Score (0-1)**: Comprehensive assessment of mapping quality
  - `0.8-1.0`: Excellent performance
  - `0.6-0.8`: Good performance
  - `0.4-0.6`: Moderate performance
  - `0.0-0.4`: Poor performance

- **Accuracy Score (0-1)**: Semantic correctness of individual mappings
- **Completeness Score (0-1)**: Coverage of expected mappings

### Traditional Metrics

- **Accuracy**: Percentage of correct predictions
- **Precision**: Quality of positive predictions (fewer false positives)
- **Recall**: Coverage of actual positives (fewer false negatives)
- **F1-Score**: Balanced measure of precision and recall

### Interpreting Results

**High LangChain, Low Traditional**: Prompts understand semantics but struggle with exact matching
**Low LangChain, High Traditional**: Prompts match exactly but miss semantic nuances
**Both Low**: Fundamental prompt issues requiring significant improvement
**Both High**: Well-performing prompts suitable for production use

## 🛠️ Customization

### Adding New Test Cases

1. **Add to CSV**: Update `csv/csv_mapping_test_cases.csv` with new test cases
2. **Add Expected Mappings**: Update `csv/expected_mappings.csv` with ground truth
3. **Validate**: Run `test_setup.py` to ensure data consistency

### Creating New Prompts

1. **Create Template**: Add new `.txt` file in `src/prompts/`
2. **Use Variables**: Include placeholders like `{source_schema}`, `{target_schema}`
3. **Test**: Use `debug_cases.py` to test on specific cases
4. **Evaluate**: Run `simple_demo.py` to compare with existing prompts

### Modifying Evaluation Criteria

1. **Edit LangChain Evaluator**: Modify criteria in `src/evaluation/langchain_evaluator.py`
2. **Adjust Metrics**: Customize calculations in `src/evaluation/metrics.py`
3. **Add New Evaluators**: Create additional evaluation methods as needed

## 📋 Dependencies

- **Python 3.8+**
- **LangChain**: LLM framework and evaluation capabilities
- **OpenAI**: GPT models for column mapping
- **Pandas**: Data manipulation and CSV handling
- **NumPy**: Numerical computations
- **Scikit-learn**: Traditional metrics calculation
- **Python-dotenv**: Environment variable management

## 🤝 Contributing

1. **Fork the repository**
2. **Create feature branch**: `git checkout -b feature/improvement`
3. **Add test cases**: Include new scenarios in CSV files
4. **Test thoroughly**: Use debugging tools to validate changes
5. **Submit pull request**: Include evaluation results and documentation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **LangChain Team**: For providing the [evaluation framework](https://python.langchain.com/docs/concepts/evaluation/)
- **OpenAI**: For GPT models enabling semantic understanding
- **Data Migration Community**: For real-world use cases and feedback

---

**Ready to improve your CSV column mapping prompts?** Start with `python simple_demo.py` to see current performance, then use `python debug_cases.py` to dive deep into specific issues and iteratively improve your prompts! 🚀

## 📊 Evaluation Workflow Diagram

The following diagram illustrates our comprehensive evaluation workflow using LangChain's evaluation framework:

![LangChain Evaluation Workflow](langsmith_evaluate-7d48643f3e4c50d77234e13feb95144d.png)

This workflow demonstrates how we systematically evaluate CSV column mapping prompts through multiple layers:

1. **Input Layer**: Test cases, expected mappings, prompt templates, and configuration
2. **Processing Layer**: Column mapping agent and data loading components
3. **Evaluation Layer**: LangChain evaluator, traditional metrics, and multi-prompt comparison
4. **Analysis Layer**: Debug tools, pattern analysis, and improvement suggestions
5. **Output Layer**: Results, recommendations, and iterative improvement cycle

The iterative improvement cycle (shown in orange) allows for continuous refinement of prompts based on evaluation results and failure analysis.

