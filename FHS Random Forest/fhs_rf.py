import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold
)
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH    = os.path.join(SCRIPT_DIR, 'pipeline.pkl')
INTERNAL_VAL_DIR = os.path.join(SCRIPT_DIR, 'Internal Validation')
os.makedirs(INTERNAL_VAL_DIR, exist_ok=True)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Mean absolute calibration error weighted by bin sample size."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() > 0:
            ece += mask.sum() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return ece / len(y_true)


def bootstrap_auc_ci(y_true, y_prob, n_boot=1000, alpha=0.05, seed=42):
    """Percentile bootstrap 95% CI for AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true.iloc[idx].nunique() < 2:
            continue
        aucs.append(roc_auc_score(y_true.iloc[idx], y_prob[idx]))
    lb = np.percentile(aucs, 100 * alpha / 2)
    ub = np.percentile(aucs, 100 * (1 - alpha / 2))
    return lb, ub


def decision_curve_analysis(y_true, y_prob, thresholds=None):
    """
    Net benefit of the model vs. treat-all and treat-none strategies.
    Net benefit = (TP/n) - (FP/n) * (t / (1-t)), where t is the risk threshold.
    """
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.50, 200)
    n = len(y_true)
    prevalence = y_true.mean()
    nb_model, nb_treat_all = [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        nb_model.append((tp / n) - (fp / n) * (t / (1 - t)))
        nb_treat_all.append(prevalence - (1 - prevalence) * (t / (1 - t)))
    return thresholds, np.array(nb_model), np.array(nb_treat_all)


def print_threshold_metrics(label, threshold, y_true, y_prob):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    TP, TN = cm[1, 1], cm[0, 0]
    FP, FN = cm[0, 1], cm[1, 0]
    sens = TP / (TP + FN)
    spec = TN / (TN + FP)
    ppv  = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    npv  = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    print(f"\n--- Threshold: {label} ({threshold:.4f}) ---")
    print(f"  Sensitivity (Recall): {sens:.4f}")
    print(f"  Specificity:          {spec:.4f}")
    print(f"  PPV (Precision):      {ppv:.4f}")
    print(f"  NPV:                  {npv:.4f}")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(SCRIPT_DIR, '..', 'Data', 'framingham_heart_study.csv'))
    print(f"Loaded dataset: {len(df)} rows")

    # All features — RF randomly subsamples features at each split (max_features).
    # Correlated predictors can share importance, complicating interpretation.
    features = [
        'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
        'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
        'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose',
    ]
    x = df[features]
    y = df['TenYearCHD']

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    if os.path.exists(PIPELINE_PATH):
        pipeline = joblib.load(PIPELINE_PATH)
        print("Loaded saved pipeline.")
    else:
        base_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            # No StandardScaler — RF splits are rank-based and scale-invariant.
            #
            # oob_score=True: predict each training row using trees whose
            # bootstrap samples omitted it. The fraction varies with max_samples.
            # CV compares uniform and balanced class weights below.
            ('model', RandomForestClassifier(
                oob_score=True,
                random_state=42,
                n_jobs=-1,
            )),
        ])
        # Tune via 5-fold stratified CV on AUC.
        # n_estimators: try 100–399 trees, allowing for diminishing returns.
        # max_depth: compare shallow options with no explicit depth limit.
        # min_samples_leaf: raised floor to 10 to limit small, unstable leaves.
        # max_features: 'sqrt' and 'log2' both give 3 candidates for 15 features.
        # max_samples: vary the bootstrap fraction to explore tree diversity.
        # class_weight: let CV choose — balanced weighting may affect both
        #   AUC and calibration. Apply isotonic calibration in either case.
        param_dist = {
            'model__n_estimators':      randint(100, 400),
            'model__max_depth':         [5, 10, 15, None],
            'model__min_samples_leaf':  randint(10, 55),
            'model__max_features':      ['sqrt', 'log2'],
            'model__max_samples':       uniform(0.6, 0.4),
            'model__class_weight':      [None, 'balanced'],
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = RandomizedSearchCV(
            base_pipeline, param_dist,
            n_iter=60, cv=cv,
            scoring='roc_auc', n_jobs=-1, verbose=1,
            random_state=42,
        )
        grid.fit(x_train, y_train)  # 60 × 5 = 300 CV fits, then refit
        print(f"Best params: {grid.best_params_}")
        print(f"Best CV AUC: {grid.best_score_:.4f}")
        # As for DT, fit an isotonic mapping on each forest's held-out fold
        # to address possible overconfidence at high predicted probabilities.
        pipeline = CalibratedClassifierCV(
            grid.best_estimator_, method='isotonic', cv=5
        )
        pipeline.fit(x_train, y_train)
        joblib.dump(pipeline, PIPELINE_PATH)
        print("Trained and saved pipeline.")

    # CalibratedClassifierCV trains one RF per fold; collect all for importances.
    rf_models = [
        cal.estimator.named_steps['model']
        for cal in pipeline.calibrated_classifiers_
    ]
    rf_model = rf_models[0]  # used only for OOB score (fold-0 estimate)
    y_prob = pipeline.predict_proba(x_test)[:, 1]

    # --- OOB Score (RF-specific) ---
    # This describes one forest before calibration.
    print(f"\nOOB Accuracy (first calibration fold): {rf_model.oob_score_:.4f}  "
          f"(training-set internal estimate — not comparable to test AUC)")

    # Fictional example for demonstration only. Values follow the feature order above.
    example_patient = pd.DataFrame(
        [[0, 53, 3, 0, 0, 0, 0, 0, 0, 203, 117, 76, 24.6, 71, 89]],
        columns=features
    )
    example_risk = pipeline.predict_proba(example_patient)[0][1]
    print(f"Example model output for 10-year CHD: {example_risk:.1%}")

    # --- Discrimination ---
    auc = roc_auc_score(y_test, y_prob)
    auc_lb, auc_ub = bootstrap_auc_ci(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    print(f"\nAUC:   {auc:.4f} (95% CI {auc_lb:.4f}–{auc_ub:.4f})")
    print(f"AP:    {auprc:.4f}  (baseline prevalence: {y_test.mean():.4f})")

    # --- Calibration ---
    brier = brier_score_loss(y_test, y_prob)
    ece = expected_calibration_error(y_test.values, y_prob)
    print(f"Brier: {brier:.4f}  (lower is better; 0 = perfect)")
    print(f"ECE:   {ece:.4f}  (mean |predicted − observed| per bin, weighted by bin size)")

    # --- ROC Curve ---
    fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f} (95% CI {auc_lb:.3f}–{auc_ub:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Random Forest')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'roc_curve.png'))
    plt.show()

    # --- Threshold selection ---
    # Youden's J: equal weight to sensitivity and specificity.
    youden_idx = np.argmax(tpr - fpr)
    youden_threshold = thresholds_roc[youden_idx]

    # Among thresholds reaching ≥80% sensitivity, maximise specificity.
    # Both thresholds are selected and evaluated on the same test outcomes.
    sens_80_mask = np.where(tpr >= 0.80)[0]
    if len(sens_80_mask):
        clinical_idx = sens_80_mask[np.argmax(1 - fpr[sens_80_mask])]
        clinical_threshold = thresholds_roc[clinical_idx]
    else:
        clinical_threshold = youden_threshold
        print("Warning: could not achieve ≥80% sensitivity; using Youden threshold.")

    print_threshold_metrics("Youden's J",           youden_threshold,   y_test, y_prob)
    print_threshold_metrics("Target ≥80% sens", clinical_threshold, y_test, y_prob)

    # --- Risk stratification tiers ---
    print("\n--- Illustrative score bands (zero excluded) ---")
    bins   = [0.0, 0.10, 0.20, 1.0]
    labels = ['(0%, 10%]', '(10%, 20%]', '(20%, 100%]']
    tiers  = pd.cut(y_prob, bins=bins, labels=labels)
    y_test_arr = y_test.values
    for tier in labels:
        mask = (tiers == tier)
        n_tier = mask.sum()
        if n_tier > 0:
            observed_rate = y_test_arr[mask].mean()
            print(f"  {tier}: n={n_tier} ({n_tier / len(y_test):.1%} of test set), "
                  f"observed CHD rate={observed_rate:.1%}")

    # --- Precision-Recall Curve ---
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    plt.figure()
    plt.plot(recall_vals, precision_vals, label=f'AP = {auprc:.4f}')
    plt.axhline(y_test.mean(), color='r', linestyle='--',
                label=f'No-skill baseline ({y_test.mean():.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve — Random Forest')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'precision_recall_curve.png'))
    plt.show()

    # --- Cross-validation ---
    cv_auc = cross_val_score(pipeline, x_train, y_train, cv=5, scoring='roc_auc')
    print(f"\n5-Fold CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    # --- Calibration Curve ---
    # RF probabilities are typically better calibrated than a single DT (averaging
    # smooths out the step-wise leaf fractions), but may still be slightly
    # overconfident or underconfident at the tails.
    # Quantile bins aim for similar counts, though tied scores can make them uneven.
    prop_true, prop_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy='quantile')
    plt.figure()
    plt.plot(prop_pred, prop_true, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect calibration')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Observed Probability')
    plt.title(f'Calibration Curve  (Brier = {brier:.4f}, ECE = {ece:.4f})')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'calibration_curve.png'))
    plt.show()

    # --- Decision Curve Analysis ---
    dca_thresh, nb_model, nb_treat_all = decision_curve_analysis(
        y_test_arr, y_prob
    )
    plt.figure()
    plt.plot(dca_thresh, nb_model,     label='Model')
    plt.plot(dca_thresh, nb_treat_all, label='Treat All', linestyle='--')
    plt.axhline(0, color='k', linestyle=':', label='Treat None')
    plt.xlabel('Risk Threshold')
    plt.ylabel('Net Benefit')
    plt.title('Decision Curve Analysis — Random Forest')
    plt.legend()
    plt.ylim(-0.05, None)
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'decision_curve.png'))
    plt.show()

    # --- Feature Importance (mean Gini decrease ± std across trees) ---
    # Average importances across all 5 calibration-fold RF models so the estimate
    # uses the full training set rather than a single ~80% fold. Pool all trees
    # from all folds for the std to describe variation across trees.
    # Note: Gini importance is biased toward high-cardinality continuous features
    # — see permutation importance below for a complementary measure.
    importances = np.mean([m.feature_importances_ for m in rf_models], axis=0)
    all_trees = [tree for m in rf_models for tree in m.estimators_]
    std = np.std([tree.feature_importances_ for tree in all_trees], axis=0)
    importance = pd.DataFrame({
        'Variable':   features,
        'Importance': importances,
        'Std':        std,
    }).sort_values('Importance')
    print(f"\nFeature Importances (Gini, mean ± std across trees):")
    print(importance[['Variable', 'Importance', 'Std']].to_string(index=False))

    plt.figure()
    plt.barh(
        importance['Variable'], importance['Importance'],
        xerr=importance['Std'], capsize=3
    )
    plt.xlabel('Gini Importance (mean ± std across trees)')
    plt.title('Feature Importance — Random Forest (Gini)')
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'feature_importance_gini.png'), bbox_inches='tight')
    plt.show()

    # --- Permutation Importance (test-set based) ---
    # Measure the AUC drop when each feature is shuffled on the test set.
    # A correlated feature may still supply similar information.
    perm = permutation_importance(
        pipeline, x_test, y_test,
        n_repeats=30, random_state=42, scoring='roc_auc', n_jobs=-1
    )
    perm_df = pd.DataFrame({
        'Variable':   features,
        'Importance': perm.importances_mean,
        'Std':        perm.importances_std,
    }).sort_values('Importance')
    print(f"\nFeature Importances (Permutation, mean ± std, AUC drop on test set):")
    print(perm_df[['Variable', 'Importance', 'Std']].to_string(index=False))

    plt.figure()
    plt.barh(
        perm_df['Variable'], perm_df['Importance'],
        xerr=perm_df['Std'], capsize=3
    )
    plt.xlabel('Permutation Importance (mean AUC drop ± std, 30 repeats)')
    plt.title('Feature Importance — Random Forest (Permutation)')
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'feature_importance_permutation.png'), bbox_inches='tight')
    plt.show()
