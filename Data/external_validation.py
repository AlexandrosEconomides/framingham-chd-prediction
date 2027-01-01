"""
Exploratory cross-dataset evaluation of ten-year CHD models
===========================================================
Compare Framingham model scores with the secondary dataset's `cardio` label
(external_validation_set.csv). Its definition, follow-up and population are
unverified. Ranking against `cardio` cannot validate ten-year CHD risk.

IMPORTANT LIMITATIONS
---------------------
1. AUROC and average precision (AP) describe ranking against `cardio` only.
   The Brier score, calibration and decision curves cannot establish CHD
   calibration or clinical benefit in the secondary dataset.

2. Cholesterol and glucose categories are assigned assumed values in mg/dL:
     cholesterol: 1→180, 2→215, 3→260
     glucose:     1→85,  2→110, 3→140

3. Several predictors are placeholders or proxies:
     BPMeds, prevalentStroke → 0
     education, heartRate    → NaN (handled according to the model)
     cigsPerDay              → smoke × 10 (assumed consumption)
     prevalentHyp            → ap_hi ≥ 140 or ap_lo ≥ 90
     diabetes                → gluc ≥ 2
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless — saves PNGs without requiring a display
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')

ROOT         = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(ROOT, '..')

# ── Feature lists ──────────────────────────────────────────────────────────────
FEATURES_FULL = [
    'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
    'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
    'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose',
]
FEATURES_LR = [
    'male', 'age', 'cigsPerDay', 'BPMeds', 'prevalentStroke',
    'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'glucose',
]

MODELS = {
    'Logistic Regression': {
        'path': os.path.join(PROJECT_ROOT, 'FHS Logistic Regression', 'pipeline.pkl'),
        'features': FEATURES_LR,
    },
    'Decision Tree': {
        'path': os.path.join(PROJECT_ROOT, 'FHS Decision Tree', 'pipeline.pkl'),
        'features': FEATURES_FULL,
    },
    'Random Forest': {
        'path': os.path.join(PROJECT_ROOT, 'FHS Random Forest', 'pipeline.pkl'),
        'features': FEATURES_FULL,
    },
    'Gradient Boosting': {
        'path': os.path.join(PROJECT_ROOT, 'FHS Gradient Boosting', 'pipeline.pkl'),
        'features': FEATURES_FULL,
    },
    'Neural Network': {
        'path': os.path.join(PROJECT_ROOT, 'FHS Neural Network', 'pipeline.pkl'),
        'features': FEATURES_FULL,
    },
}


# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess_external(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Map the secondary dataset onto the Framingham
    feature schema. Returns (X, y) where X has the 15 Framingham features
    and y is the binary cardio label.
    """
    d = df.copy()

    # ── Derive features that require original columns ──────────────────────────
    # prevalentHyp proxy from the available blood pressure values
    d['prevalentHyp'] = ((d['ap_hi'] >= 140) | (d['ap_lo'] >= 90)).astype(int)

    # diabetes proxy from glucose category alone
    d['diabetes'] = (d['gluc'] >= 2).astype(int)

    # cigsPerDay: no per-day data — 0 for non-smokers, 10 for smokers
    # (assumed value for this exploratory analysis)
    d['cigsPerDay'] = d['smoke'] * 10

    # ── Unit / scale conversions ──────────────────────────────────────────────
    # Assume age is in days and convert to years
    d['age'] = (d['age'] / 365.25).round(1)

    # Assume gender: 1=F, 2=M → male: 0=F, 1=M
    d['male'] = (d['gender'] - 1).astype(int)

    # BMI: weight (kg) / height (m)²
    d['BMI'] = d['weight'] / (d['height'] / 100) ** 2

    # Cholesterol category → assumed values in mg/dL
    chol_map = {1: 180.0, 2: 215.0, 3: 260.0}
    d['totChol'] = d['cholesterol'].map(chol_map)

    # Glucose category → assumed values in mg/dL
    gluc_map = {1: 85.0, 2: 110.0, 3: 140.0}
    d['glucose'] = d['gluc'].map(gluc_map)

    # ── Direct renames ─────────────────────────────────────────────────────────
    d.rename(columns={'ap_hi': 'sysBP', 'ap_lo': 'diaBP', 'smoke': 'currentSmoker'},
             inplace=True)

    # ── Unavailable predictors: assumed zeros or missing values ───────────────
    d['BPMeds']          = 0
    d['prevalentStroke'] = 0
    d['education']       = np.nan
    d['heartRate']       = np.nan

    # ── Target ────────────────────────────────────────────────────────────────
    y = d['cardio'].copy()

    X = d[FEATURES_FULL].copy()
    return X, y


# ── Metric helpers ─────────────────────────────────────────────────────────────

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                                n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() > 0:
            ece += mask.sum() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return ece / len(y_true)


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray,
                     n_boot: int = 1000, alpha: float = 0.05,
                     seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lb = np.percentile(aucs, 100 * alpha / 2)
    ub = np.percentile(aucs, 100 * (1 - alpha / 2))
    return lb, ub


def decision_curve_analysis(y_true: np.ndarray, y_prob: np.ndarray,
                             thresholds=None):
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


def print_threshold_metrics(label: str, threshold: float,
                             y_true: np.ndarray, y_prob: np.ndarray) -> None:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    TP, TN = cm[1, 1], cm[0, 0]
    FP, FN = cm[0, 1], cm[1, 0]
    sens = TP / (TP + FN)
    spec = TN / (TN + FP)
    ppv  = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    npv  = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    print(f"\n  --- Threshold: {label} ({threshold:.4f}) ---")
    print(f"    Sensitivity (Recall): {sens:.4f}")
    print(f"    Specificity:          {spec:.4f}")
    print(f"    PPV (Precision):      {ppv:.4f}")
    print(f"    NPV:                  {npv:.4f}")


# ── Per-model evaluation ───────────────────────────────────────────────────────

def evaluate_model(name: str, pipeline, X_full: pd.DataFrame,
                   y: np.ndarray, features: list[str]) -> dict:
    X = X_full[features]
    y_prob = pipeline.predict_proba(X)[:, 1]

    auc   = roc_auc_score(y, y_prob)
    auc_lb, auc_ub = bootstrap_auc_ci(y, y_prob)
    auprc = average_precision_score(y, y_prob)
    brier = brier_score_loss(y, y_prob)
    ece   = expected_calibration_error(y, y_prob)
    prevalence = y.mean()

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  AUC:   {auc:.4f} (95% CI {auc_lb:.4f}–{auc_ub:.4f})")
    print(f"  AP:    {auprc:.4f}  (no-skill baseline: {prevalence:.4f})")
    print(f"  Brier: {brier:.4f}  (lower is better; 0=perfect for cardio)")
    print(f"  ECE:   {ece:.4f}  ⚠ calibration not comparable (target mismatch)")

    # Thresholds are selected and scored on the same secondary outcomes.
    fpr, tpr, thresholds_roc = roc_curve(y, y_prob)
    youden_idx = np.argmax(tpr - fpr)
    youden_threshold = thresholds_roc[youden_idx]

    sens_80_mask = np.where(tpr >= 0.80)[0]
    if len(sens_80_mask):
        clinical_idx = sens_80_mask[np.argmax(1 - fpr[sens_80_mask])]
        clinical_threshold = thresholds_roc[clinical_idx]
    else:
        clinical_threshold = youden_threshold
        print("  Warning: could not achieve ≥80% sensitivity; using Youden threshold.")

    print_threshold_metrics("Youden's J",           youden_threshold,   y, y_prob)
    print_threshold_metrics("Target ≥80% sens", clinical_threshold, y, y_prob)

    # Risk tiers
    print("\n  --- Illustrative score bands (zero excluded) ---")
    bins   = [0.0, 0.10, 0.20, 1.0]
    labels = ['(0%, 10%]', '(10%, 20%]', '(20%, 100%]']
    tiers  = pd.cut(y_prob, bins=bins, labels=labels)
    for tier in labels:
        mask = np.asarray(tiers == tier, dtype=bool)
        n_tier = mask.sum()
        if n_tier > 0:
            observed_rate = y[mask].mean()
            print(f"    {tier}: n={n_tier} ({n_tier/len(y):.1%}), "
                  f"observed cardio rate={observed_rate:.1%}")

    # ── Plots ──────────────────────────────────────────────────────────────────
    safe    = name.replace(' ', '_').lower()
    out_dir = os.path.join(PROJECT_ROOT, f'FHS {name}', 'External Validation')
    os.makedirs(out_dir, exist_ok=True)

    # ROC
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f} (95% CI {auc_lb:.3f}–{auc_ub:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve — {name}\nExploratory cross-dataset evaluation (cardio)')
    plt.legend()
    plt.savefig(os.path.join(out_dir, f'{safe}_roc.png'))
    plt.close()

    # Precision-Recall
    precision_vals, recall_vals, _ = precision_recall_curve(y, y_prob)
    plt.figure()
    plt.plot(recall_vals, precision_vals, label=f'AP = {auprc:.4f}')
    plt.axhline(prevalence, color='r', linestyle='--',
                label=f'No-skill baseline ({prevalence:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall — {name}\nExploratory cross-dataset evaluation (cardio)')
    plt.legend()
    plt.savefig(os.path.join(out_dir, f'{safe}_pr.png'))
    plt.close()

    # Calibration
    prop_true, prop_pred = calibration_curve(y, y_prob, n_bins=10, strategy='quantile')
    plt.figure()
    plt.plot(prop_pred, prop_true, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], linestyle='--', label='Identity line')
    plt.xlabel('Model score for ten-year CHD')
    plt.ylabel('Observed proportion with cardio = 1')
    plt.title(f'Calibration — {name}  (Brier={brier:.4f}, ECE={ece:.4f})\n'
              f'Exploratory comparison with cardio (target mismatch)')
    plt.legend()
    plt.savefig(os.path.join(out_dir, f'{safe}_calibration.png'))
    plt.close()

    # DCA
    dca_thresh, nb_model_arr, nb_treat_all_arr = decision_curve_analysis(y, y_prob)
    plt.figure()
    plt.plot(dca_thresh, nb_model_arr,     label='Model')
    plt.plot(dca_thresh, nb_treat_all_arr, label='Treat All', linestyle='--')
    plt.axhline(0, color='k', linestyle=':', label='Treat None')
    plt.xlabel('Score threshold (illustrative only)')
    plt.ylabel('Net Benefit')
    plt.title(f'Decision Curve — {name}\nExploratory cross-dataset evaluation (cardio)')
    plt.legend()
    plt.ylim(-0.05, None)
    plt.savefig(os.path.join(out_dir, f'{safe}_dca.png'))
    plt.close()

    return {
        'Model':  name,
        'AUC':    auc,
        'AUC_LB': auc_lb,
        'AUC_UB': auc_ub,
        'AUPRC':  auprc,
        'Brier':  brier,
        'ECE':    ece,
    }


# ── Neural Network loader ──────────────────────────────────────────────────────

def load_nn_pipeline(artifact_path: str):
    """
    Reconstruct the FHSNetWrapper from the dict artifact saved by fhs_nn.py.
    Imports FHSNet / FHSNetWrapper directly from the NN script to avoid
    redefining the architecture here.
    """
    import torch
    nn_dir = os.path.join(PROJECT_ROOT, 'FHS Neural Network')
    if nn_dir not in sys.path:
        sys.path.insert(0, nn_dir)
    from fhs_nn import FHSNet, FHSNetWrapper  # noqa: E402

    device = torch.device(
        'mps'  if torch.backends.mps.is_available()  else
        'cuda' if torch.cuda.is_available()           else
        'cpu'
    )
    artifact = joblib.load(artifact_path)
    net = FHSNet(**artifact['model_kwargs']).to(device)
    net.load_state_dict(artifact['model_state_dict'])
    net.eval()
    return FHSNetWrapper(
        net, artifact['imputer'], artifact['scaler'],
        artifact['calibrator'], device,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Loading secondary dataset for exploratory cross-dataset evaluation …")
    ext_raw = pd.read_csv(os.path.join(ROOT, 'external_validation_set.csv'), sep=';')
    print(f"  Rows: {len(ext_raw):,}  |  Columns: {list(ext_raw.columns)}")
    print(f"  Cardio prevalence: {ext_raw['cardio'].mean():.1%}")

    print("\nPreprocessing …")
    X_val, y_val = preprocess_external(ext_raw)
    y_val_arr = y_val.values
    print(f"  Output shape: {X_val.shape}")
    print(f"  Missing values after preprocessing:\n{X_val.isnull().sum()[X_val.isnull().sum() > 0]}")

    print("\n" + "="*60)
    print("  PREPROCESSING LIMITATIONS (see module docstring)")
    print("="*60)
    print("  • The cardio label has no verified ten-year CHD definition")
    print("  • cholesterol & gluc mapped from 3-level categories to assumed values in mg/dL")
    print("  • BPMeds, prevalentStroke filled with 0")
    print("  • education, heartRate set to NaN (handling varies by model)")
    print("  • cigsPerDay = smoke × 10 (heuristic)")
    print("  • Secondary population and follow-up are unverified")

    results = []
    for model_name, cfg in MODELS.items():
        if not os.path.exists(cfg['path']):
            print(f"\n⚠  {model_name}: pipeline.pkl not found at {cfg['path']}, skipping.")
            continue
        try:
            if model_name == 'Neural Network':
                pipeline = load_nn_pipeline(cfg['path'])
            else:
                pipeline = joblib.load(cfg['path'])
            result = evaluate_model(
                model_name, pipeline, X_val, y_val_arr, cfg['features']
            )
            results.append(result)
        except Exception as exc:
            print(f"\n⚠  {model_name}: failed with error — {exc}")

    # ── Summary table ──────────────────────────────────────────────────────────
    if results:
        summary = pd.DataFrame(results)
        summary['AUC (95% CI)'] = summary.apply(
            lambda r: f"{r['AUC']:.4f} ({r['AUC_LB']:.3f}–{r['AUC_UB']:.3f})", axis=1
        )
        print("\n\n" + "="*60)
        print("  EXPLORATORY CROSS-DATASET SUMMARY (cardio) — AUPRC reports AP")
        print("="*60)
        print(summary[['Model', 'AUC (95% CI)', 'AUPRC', 'Brier', 'ECE']].to_string(index=False))
        summary.to_csv(os.path.join(ROOT, 'external_validation_summary.csv'), index=False)
        print(f"\nPlots saved to each model's 'External Validation/' folder.")
