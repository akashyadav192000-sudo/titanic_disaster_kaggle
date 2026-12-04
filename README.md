# Titanic Survival Prediction — Random Forest Classifier

A clean, end-to-end machine learning pipeline built to predict passenger survival on the Kaggle **Titanic - Machine Learning from Disaster** dataset using a regularized **Random Forest (`RandomForestClassifier`)** model.

## Project Overview

This repository contains the complete data preprocessing, train/validation evaluation, model serialization, and Kaggle submission workflow. Tree depth (`max_depth=6`) and ensemble size (`n_estimators=200`) are tuned to balance bias and variance, preventing overfitting on noisy passenger records while generalizing cleanly to unseen test data.

## Project Structure

```text
├── data/
│   ├── train.csv                  # Kaggle training dataset (891 rows)
│   └── test.csv                   # Kaggle test dataset (418 rows)
├── titanic.py            # Main training, evaluation, and submission script
├── titanic_rf_artifacts.pkl       # Exported model, scaler, and imputation artifacts
├── submission.csv                 # Final Kaggle competition submission file
└── README.md                      # Project documentation
```

## Preprocessing Pipeline

All imputation statistics and scaling parameters are computed strictly from the training data before transforming validation and Kaggle test sets to prevent data leakage:

1. **Feature Selection:** Dropped identifier and high-cardinality text columns (`PassengerId`, `Name`, `Ticket`, `Cabin`), retaining `7` core features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, and `Embarked`.
2. **Missing Value Imputation:**
   * `Age`: Imputed using the floored training set mean (`np.floor(x['Age'].mean())`).
   * `Embarked`: Imputed using the training set mode (`'S'`).
   * `Fare`: Imputed using the training set median (`x['Fare'].median()`) to safely handle missing values in `test.csv`.
3. **Categorical Encoding:**
   * `Sex`: Mapped binary (`male` $\rightarrow$ `0`, `female` $\rightarrow$ `1`).
   * `Embarked`: Encoded cleanly (`S` $\rightarrow$ `0`, `C` $\rightarrow$ `1`, `Q` $\rightarrow$ `2`).
4. **Feature Scaling:** Standardized features using `StandardScaler` (`fit_transform` on training data, `transform` on test data).

## Model Architecture & Hyperparameters

```python
RandomForestClassifier(
    n_estimators=200,
    criterion="gini",
    max_depth=6,
    bootstrap=True,
    random_state=42
)
```

| Parameter | Value | Role |
| :--- | :--- | :--- |
| `n_estimators` | `200` | Builds an ensemble of 200 trees to reduce prediction variance |
| `criterion` | `'gini'` | Evaluates split quality using Gini impurity |
| `max_depth` | `6` | Limits tree depth to prevent memorizing training noise |
| `bootstrap` | `True` | Trains each tree on a random bootstrap sample of the dataset |
| `random_state` | `42` | Ensures reproducible splits and predictions |

## Requirements & Installation

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn
```

## Usage

### 1. Train the Model & Generate Kaggle Submission

Ensure `train.csv` and `test.csv` are placed inside the `./data/` directory, then run:

```bash
python train_and_submit.py
```

This script will:
* Split the training data (`80/20` train/validation split) and print the out-of-sample validation accuracy score.
* Generate `./submission.csv` formatted with `PassengerId` and `Survived` columns ready for Kaggle upload.
* Export `./titanic_rf_artifacts.pkl` containing the trained `RandomForestClassifier`, fitted `StandardScaler`, imputation values, and feature column order.

### 2. Load Saved Artifacts for Inference

To reuse the trained model and preprocessing parameters in another script without retraining:

```python
import pickle
import pandas as pd

with open("./titanic_rf_artifacts.pkl", "rb") as f:
    artifacts = pickle.load(f)

model = artifacts["model"]
scaler = artifacts["scaler"]
mean_age = artifacts["mean_age"]
embarked_mode = artifacts["embarked"]
feature_cols = artifacts["feature_columns"]

# Preprocess new data using saved training statistics
new_data = pd.read_csv("./data/test.csv")
df = new_data[feature_cols].copy()
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Age"] = df["Age"].fillna(mean_age)
df["Embarked"] = df["Embarked"].fillna(embarked_mode).map({"S": 0, "C": 1, "Q": 2})

X_scaled = scaler.transform(df)
predictions = model.predict(X_scaled)
```

## Future Improvements

* **Feature Engineering:** Extract passenger titles (`Mr`, `Mrs`, `Miss`, `Master`) from `Name` and engineer `FamilySize = SibSp + Parch + 1` and `IsAlone` features.
* **Cross-Validation:** Use 5-fold `StratifiedKFold` cross-validation to evaluate generalization across all splits.
* **Pipeline Consolidation:** Bundle `SimpleImputer`, `OrdinalEncoder`, `StandardScaler`, and `RandomForestClassifier` into a single `sklearn.pipeline.Pipeline` with `ColumnTransformer`.
