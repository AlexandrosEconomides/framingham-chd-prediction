import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold
)
from scipy.stats import loguniform, randint
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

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

    # All features — scikit-learn's HistGradientBoostingClassifier handles NaNs.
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
        # HistGradientBoostingClassifier handles NaN natively — no sklearn
        # Pipeline or SimpleImputer required. Missing values are binned
        # separately and the best direction is learned during training.
        #
        # class_weight=None: balanced weighting can shift predicted probabilities.
        # Explore sensitivity separately via threshold selection.
        #
        # verbose=0: suppresses per-iteration training log.
        base_model = HistGradientBoostingClassifier(
            random_state=42,
            verbose=0,
        )
        # Tune via 5-fold stratified CV on AUC.
        # Earlier test performance informed the switch from a 72-combination
        # grid to RandomizedSearchCV, so this holdout has influenced development.
        # learning_rate + max_iter: gradient boosting's bias-variance dial.
        #   Lower learning rates can require more iterations.
        # max_leaf_nodes: controls tree complexity per boosting round.
        # min_samples_leaf: limits small leaves, regardless of class counts.
        # l2_regularization: L2 penalty on leaf values, complementing
        #   min_samples_leaf for smoother predictions.
        param_dist = {
            'learning_rate':     loguniform(0.01, 0.3),
            'max_iter':          randint(100, 600),
            'max_leaf_nodes':    randint(10, 64),
            'min_samples_leaf':  randint(10, 60),
            'l2_regularization': loguniform(1e-4, 1.0),
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = RandomizedSearchCV(
            base_model, param_dist, n_iter=60, cv=cv,
            scoring='roc_auc', n_jobs=-1, verbose=1, random_state=42
        )
        grid.fit(x_train, y_train)
        print(f"Best params: {grid.best_params_}")
        print(f"Best CV AUC: {grid.best_score_:.4f}")
        # Fit an isotonic mapping on each model's held-out fold to address
        # possible over/under-confidence after hyperparameter tuning.
        pipeline = CalibratedClassifierCV(
            grid.best_estimator_, method='isotonic', cv=5
        )
        pipeline.fit(x_train, y_train)
        joblib.dump(pipeline, PIPELINE_PATH)
        print("Trained and saved pipeline.")

    y_prob = pipeline.predict_proba(x_test)[:, 1]

    # Fictional example for demonstration only. Values follow the feature order above.
    example_patient = pd.DataFrame(
        [[0, 53, 3, 0, 0, 0, 0, 0, 0, 203, 117, 76, 24.6, 71, 89]],
        columns=features
    )
    example_risk = pipeline.predict_proba(example_patient)[0][1]
    print(f"\nExample model output for 10-year CHD: {example_risk:.1%}")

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
    plt.title('ROC Curve — Gradient Boosting')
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
    plt.title('Precision-Recall Curve — Gradient Boosting')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'precision_recall_curve.png'))
    plt.show()

    # --- Cross-validation ---
    cv_auc = cross_val_score(pipeline, x_train, y_train, cv=5, scoring='roc_auc')
    print(f"\n5-Fold CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    # --- Calibration Curve ---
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
    plt.title('Decision Curve Analysis — Gradient Boosting')
    plt.legend()
    plt.ylim(-0.05, None)
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'decision_curve.png'))
    plt.show()

    # --- Feature Importance (permutation, AUC) ---
    # Permutation importance: measures the drop in AUC when each feature's
    # values are randomly shuffled. Model-agnostic and avoids the high-
    # cardinality bias of split-count or gain measures.
    perm = permutation_importance(
        pipeline, x_test, y_test,
        n_repeats=20, random_state=42, scoring='roc_auc', n_jobs=-1
    )
    importance = pd.DataFrame({
        'Variable':   features,
        'Importance': perm.importances_mean,
        'Std':        perm.importances_std,
    }).sort_values('Importance')
    total = importance['Importance'].sum()
    importance['Importance (normalised)'] = (
        importance['Importance'] / total if total > 0 else importance['Importance']
    )
    print(f"\nFeature Importances (permutation AUC, normalised):")
    print(importance[['Variable', 'Importance (normalised)']].to_string(index=False))

    plt.figure()
    plt.barh(importance['Variable'], importance['Importance (normalised)'],
             xerr=importance['Std'] / (total if total > 0 else 1), capsize=3)
    plt.xlabel('Permutation Importance (normalised)')
    plt.title('Feature Importance — Gradient Boosting')
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'feature_importance.png'), bbox_inches='tight')
    plt.show()
