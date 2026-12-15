# Project Introduction

## Overview
**Student Dropout Prediction** is an end-to-end machine learning, deep learning, and web deployment graduation project designed to identify higher-education students at risk of dropping out by the end of their first academic year.

## Motivation
University dropout causes substantial economic, personal, and institutional harm: students lose time and tuition investment, while institutions suffer reduced graduation rates and inefficient resource allocation. Early-warning predictive systems enable universities to intervene proactively with academic advising, tutoring, and financial support before withdrawal becomes irreversible.

## System Architecture Summary
1. **Data & Modeling (`drafts/project_full_experiments.ipynb`):** UCI ML Repository dataset `id=697` (4,424 students, 36 original features → 62 engineered features), 5 traditional ML models, and 2 PyTorch neural networks evaluated with strict leakage-free 5-fold Stratified Cross-Validation.
2. **Exported Artifacts (`traditional_ml_models/` & `neural_network_backend/models/`):** Self-contained `.joblib` and `.pth` bundles paired with exact preprocessing pipelines.
3. **Production API (`neural_network_backend/main.py`):** FastAPI server exposing `/predict/lightgbm`, `/predict/ensemble`, `/predict/mlp`, and `/predict/tabular-resnet` for integration with a Next.js + TypeScript frontend.
