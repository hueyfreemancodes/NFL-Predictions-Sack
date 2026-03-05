# NFL Sack Prediction Model

**Author:** Myles Cobb
**Data Source:** NFLverse (2021–2023)

## Overview

This repository contains a comprehensive Jupyter Notebook that builds a probabilistic machine learning model to predict the likelihood of an NFL pass play resulting in a sack. 

Instead of relying solely on headline accuracy, this project prioritizes **chronological integrity**, **strict data leakage prevention** (strictly pre-snap information only), and **probabilistic calibration**. The pipeline treats the problem like a structural supply and demand equation—balancing offensive line protection capacity, defensive line pressure rates, and the quarterback's processing speed.

## Features & Methodology

The model was developed across three distinct, progressive generations:

### 1. Robust Data Pipeline & Integrity Audit
- Ingests and joins roughly 65,000 pass play records across multiple NFLverse datasets (Play-by-play, Advanced Stats, Snap Counts, Depth Charts).
- Employs a strict leakage check to guarantee that no post-snap artifacts (e.g., `air_yards`, `complete_pass`) bias the pre-snap predictions.

### 2. Feature Engineering Evolution
The project walks through an evolutionary approach to feature creation:
- **V1 (Raw Baseline):** Establishes the floor using simple trailing averages (e.g., historical QB sack rates, team net pressure rates).
- **V2 (Bayesian Shrinkage):** Upgrades the feature set by applying Bayesian shrinkage to pull small-sample, highly volatile player rates toward the league baseline, preventing variance from ruining predictions.
- **V3 (Structural Decomposition):** The final and most advanced iteration. It breaks the play down into a supply/demand problem by modeling the interaction of the offensive line, defensive line, and quarterback factors, completely replacing raw historical sack data with an advanced Expected Sacks (xSack) framework.

### 3. Model Training & Selection
- Trains, evaluates, and compares multiple state-of-the-art gradient boosting classifiers: **XGBoost, LightGBM, and CatBoost**.
- Evaluates models on severe, real-world constraints by isolating training data to 2021-2022 and predicting purely on out-of-sample 2023 season data.

### 4. Strict Calibration & Evaluation
- Performance is measured using advanced probabilistic evaluation metrics, including **ROC-AUC, PR-AUC, Brier Score, Brier Skill Score (BSS), and Mean Absolute Error (MAE)**.
- Implements calibration techniques (like Platt Scaling/Sigmoid and Isotonic Regression) via `CalibratedClassifierCV` to ensure the output probabilities reflect true real-world likelihoods.

### 5. Model Interpretability
- Incorporates **SHAP (SHapley Additive exPlanations)** values to demystify black-box predictions, revealing which exact pre-snap situations, yardline scenarios, or specific mismatch ratings most heavily dictate a sack.

## Technologies Used
- **Language:** Python
- **Data Manipulation & Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost, LightGBM, CatBoost
- **Model Explainability:** SHAP
- **Visualization:** Matplotlib, Seaborn

## Getting Started

1. Clone the repository to your local machine.
2. Ensure you have the required dependencies installed (e.g., `pip install pandas numpy scikit-learn xgboost lightgbm catboost shap matplotlib seaborn`).
3. Download the necessary `NFLverse` data files into a local `data/` directory (if not already included).
4. Run the `NFL_Sack_Precition_Final.ipynb` notebook to view the data pipeline, train the models, and inspect the SHAP value outcomes.
