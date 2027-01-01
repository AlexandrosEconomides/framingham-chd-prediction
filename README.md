# Predicting ten-year coronary heart disease in the Framingham dataset

How well do five models distinguish people with and without a recorded coronary heart disease (CHD) event over ten years? How closely do their predicted probabilities match observed event rates?

I wrote these Python pipelines to learn how to compare models for a binary outcome, `TenYearCHD`. This educational project does not implement the published Framingham Risk Score and is unsuitable for clinical decisions.

## Model comparison

Each script uses the same stratified 80/20 training and test split (`random_state=42`). Logistic regression uses 10 manually selected predictors. The other models also include `BMI`, `currentSmoker`, `education`, `diaBP` and `heartRate`. Performance differences can therefore reflect predictor choice as well as algorithm choice.

| Model | Preprocessing | Training |
| --- | --- | --- |
| [Logistic regression](FHS%20Logistic%20Regression/fhs_lr.py) | Median imputation and standardisation | scikit-learn logistic regression with `max_iter=1000` |
| [Decision tree](FHS%20Decision%20Tree/fhs_dt.py) | Median imputation | Grid search |
| [Random forest](FHS%20Random%20Forest/fhs_rf.py) | Median imputation | Randomised search |
| [Histogram gradient boosting](FHS%20Gradient%20Boosting/fhs_gb.py) | Native handling of missing values | Randomised search |
| [Neural network](FHS%20Neural%20Network/fhs_nn.py) | Median imputation and standardisation | PyTorch multilayer perceptron with Optuna tuning and early stopping |

The three tree-based models use five-fold cross-validation for tuning. All models except logistic regression use isotonic calibration to adjust probabilities. The decision tree script combines calibrated trees for prediction but exports rules from only the first calibration fold.

## Reading the results

AUROC and average precision (AP) summarise ranking performance. The Brier score measures mean squared probability error. Calibration plots compare predictions with observed event rates. Historical results have not been independently reproduced.

- **Model selection.** Earlier test results influenced the gradient boosting search. The tree-based models also reuse training data for tuning and subsequent cross-validation. Treat these scores as development estimates. Bootstrap intervals reflect test sample variation with predictions held fixed.
- **Thresholds.** The scripts select two cut-offs, one maximising Youden’s J and one targeting at least 80% sensitivity. Scoring them on the same test outcomes can make sensitivity and specificity look optimistic. This step leaves AUROC, AP and Brier scores unchanged.
- **Neural network.** Imputation and scaling use the full training partition before the inner splits. The folds used for scoring and calibration also guide early stopping. Both choices compromise the independence of those predictions. Each Optuna trial uses a different split, so its score also reflects split difficulty.
- **Boundary cases.** The expected calibration error calculation misses predictions of exactly 1. The illustrative score bands omit predictions of exactly 0.

## Exploratory cross-dataset evaluation

[The secondary script](Data/external_validation.py) compares model scores with a different label, `cardio`. Its definition and follow-up are unverified. Several predictors are proxies, for example assigning ten cigarettes per day to smokers. Ranking against `cardio` cannot validate ten-year CHD probabilities. The secondary decision curves cannot establish clinical benefit.

## Running locally

The datasets and fitted models are excluded. Data sources, versions and usage permissions remain unresolved. Use only data you have permission to use.

In a Python virtual environment, install the dependencies for all six scripts. The original package versions are unverified.

```sh
python -m pip install numpy pandas matplotlib scipy scikit-learn joblib torch optuna
```

1. Supply a comma-separated file at `Data/framingham_heart_study.csv` with the selected script’s `features` columns and binary `TenYearCHD`.
2. Run a model from the project root, for example `python "FHS Logistic Regression/fhs_lr.py"`. Each script saves plots under `Internal Validation/` and automatically reuses its own `pipeline.pkl` without checking for changes. For a fresh fit, start with no cached model in that folder.
3. Optionally, supply the semicolon-separated `Data/external_validation_set.csv` with `cardio` and the fields used in `preprocess_external`. Run `python Data/external_validation.py` to evaluate available local models. The original `External Validation/` folder name is retained. The summary CSV’s `AUPRC` column contains AP.
