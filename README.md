# ai-sentinel
# AI Sentinel

### Automated LLM Failure Investigation and Correction System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

AI Sentinel is an AI engineering project focused on
investigating, evaluating and correcting failures in
large language model responses.

The project aims to improve AI reliability through
automated failure detection, evidence-based correction
and systematic performance evaluation.

## Problem Statement

Large language models can produce incorrect, incomplete,
irrelevant or unsupported responses.

Manually identifying and investigating these failures
at scale is time-consuming.

AI Sentinel aims to provide an automated framework
for identifying, classifying and correcting AI failures.

## Planned Features

- Automated LLM response evaluation
- Factual error detection
- Hallucination detection
- Failure classification
- Evidence-based response correction
- Automated correction verification
- Model performance benchmarking
- Interactive evaluation dashboard

## Planned System Architecture

Question and Reference Evidence
        |
        v
AI Response Generation
        |
        v
Failure Detection
        |
        v
Failure Classification
        |
        v
Correction Engine
        |
        v
Verification Engine
        |
        v
Evaluation Report

## Planned Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Language Models | Hugging Face Transformers |
| NLP | Sentence Transformers |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Repository Structure

- data/ - Evaluation datasets
- src/ - Core AI modules
- tests/ - Automated tests
- notebooks/ - Model experiments
- results/ - Evaluation outputs
- docs/ - Technical documentation
- main.py - Project entry point
- requirements.txt - Planned dependencies

## Getting Started

Run the project initialization script:

```bash
python main.py
```

## Development Roadmap

- [x] Phase 1: Project initialization
- [x] Phase 2: Evaluation dataset preparation
- [x] Phase 3: AI model integration
- [ ] Phase 4: Failure detection
- [ ] Phase 5: Failure classification
- [ ] Phase 6: Correction engine
- [ ] Phase 7: Verification engine
- [ ] Phase 8: Performance benchmarking
- [ ] Phase 9: Interactive dashboard
- [ ] Phase 10: Testing and documentation

## Project Status

Currently under active development.

AI evaluation capabilities and performance results
will be added after implementation and testing.

## License

This project is licensed under the MIT License.


## Evaluation Dataset Pipeline

AI Sentinel includes a reproducible dataset preparation
pipeline using TruthfulQA, SQuAD and controlled custom
evaluation examples.

### Dataset Targets

| Source | Records |
|---|---:|
| TruthfulQA | 300 |
| SQuAD | 200 |
| Custom | 20 |
| Total | 520 |

### Dataset Quality Assurance

- Standardized evaluation schema
- Balanced correctness labels
- Reproducible question-level dataset splits
- Duplicate ID detection
- Label consistency validation
- Direct question-level leakage detection
- Automated unit tests

### Run Dataset Preparation

```bash
python main.py prepare
python main.py validate
python -m unittest discover -s tests -v
```

See [Dataset Documentation](docs/dataset_documentation.md)
for methodology, attribution and limitations.

Dataset preparation does not yet measure AI model
performance. Synthetic negatives are identified separately
from dataset-provided answers.


## Phase 3: Multi-Model AI Integration

AI Sentinel integrates two pretrained language models
using Hugging Face Transformers and PyTorch.

### Integrated Models

- Google FLAN-T5 Base
- Qwen2.5-0.5B-Instruct

### Experiment Results

- Validation questions: 20
- Total response attempts: 40
- Successful generations: 40

| Model | Attempts | Successful | Mean Latency |
|---|---:|---:|---:|
| google/flan-t5-base | 20 | 20 | 0.9220 seconds |
| Qwen/Qwen2.5-0.5B-Instruct | 20 | 20 | 10.6539 seconds |

### Implemented Features

- Automated model loading
- Multi-model response generation
- Reproducible question selection
- CPU and GPU compatibility
- Inference latency measurement
- Token usage tracking
- Generation error handling
- Model memory optimization

### Computing Environment

The experiment uses Google Colab and publicly available
pretrained models without paid inference APIs.

### Important Limitations

Successful response generation does not establish
factual correctness. Accuracy, hallucination detection
and correction effectiveness will be evaluated in
subsequent phases.

See [Model Integration Documentation](docs/model_integration.md)
for additional experimental details.
