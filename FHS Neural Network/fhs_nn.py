import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH    = os.path.join(SCRIPT_DIR, 'pipeline.pkl')
INTERNAL_VAL_DIR = os.path.join(SCRIPT_DIR, 'Internal Validation')
os.makedirs(INTERNAL_VAL_DIR, exist_ok=True)

# Prefer Apple Silicon GPU, then CUDA, then CPU.
# Note: MPS does not guarantee bit-exact reproducibility in all PyTorch ops.
DEVICE = torch.device(
    'mps'  if torch.backends.mps.is_available()  else
    'cuda' if torch.cuda.is_available()           else
    'cpu'
)


# ---------------------------------------------------------------------------
# Helper functions (verbatim from fhs_gb.py for consistency across models)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Neural network model
# ---------------------------------------------------------------------------

class FHSNet(nn.Module):
    """
    Variable-depth MLP for ten-year CHD prediction.

    Architecture per hidden layer: Linear -> BatchNorm1d -> ReLU -> Dropout
    Output layer: single raw logit (used with BCEWithLogitsLoss).

    BatchNorm before Dropout is intentional: normalising the pre-activation
    distribution before stochastic zeroing stabilises training statistics.
    """
    def __init__(self, input_dim: int, hidden_sizes: list, dropout_rate: float):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_sizes:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)   # shape: (batch,)


# ---------------------------------------------------------------------------
# sklearn-compatible wrapper (for permutation_importance and example patient)
# ---------------------------------------------------------------------------

class FHSNetWrapper:
    """
    Thin predict_proba wrapper around a trained FHSNet.
    Applies the full inference pipeline:
        raw features -> imputer -> scaler -> model -> sigmoid -> isotonic calibrator
    Always calls model.eval() to ensure BatchNorm uses running statistics
    (rather than batch statistics), which is correct for single-sample inference.
    """
    _estimator_type = "classifier"
    def __init__(self, model, imputer, scaler, calibrator, device):
        self.model      = model
        self.imputer    = imputer
        self.scaler     = scaler
        self.calibrator = calibrator
        self.device     = device
        self.classes_   = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        X_arr = np.array(X)   # accepts both DataFrame and ndarray
        X_imp = self.imputer.transform(X_arr)
        X_sc  = self.scaler.transform(X_imp)
        t = torch.tensor(X_sc, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(t)
            probs  = torch.sigmoid(logits).cpu().numpy()
        probs_cal = self.calibrator.predict(probs)
        # IsotonicRegression returns NaN for inputs outside its training range;
        # fall back to uncalibrated probability in those cases.
        nan_mask = np.isnan(probs_cal)
        if nan_mask.any():
            probs_cal[nan_mask] = probs[nan_mask]
        probs_cal = np.clip(probs_cal, 0.0, 1.0)
        return np.column_stack([1.0 - probs_cal, probs_cal])


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def _set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Returns (mean_loss, auc), using 0.5 if the loader contains only one class."""
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        total_loss += criterion(logits, y_batch).item() * len(y_batch)
        all_logits.append(logits.cpu())
        all_labels.append(y_batch.cpu())
    all_logits = torch.cat(all_logits).numpy()
    all_labels = torch.cat(all_labels).numpy()
    probs = torch.sigmoid(torch.tensor(all_logits)).numpy()
    auc = roc_auc_score(all_labels, probs) if len(np.unique(all_labels)) > 1 else 0.5
    return total_loss / len(loader.dataset), auc


def fit_model(hidden_sizes, dropout_rate, lr, weight_decay, batch_size,
              X_tr, y_tr, X_val, y_val, device,
              max_epochs=300, patience=20, seed=42, trial=None):
    """
    Train FHSNet with early stopping on validation loss.
    Returns the model restored to the best-validation-loss checkpoint.
    If `trial` is provided, reports intermediate AUCs and prunes if needed.
    """
    _set_seed(seed)
    model = FHSNet(X_tr.shape[1], hidden_sizes, dropout_rate).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )
    train_loader = _make_loader(X_tr, y_tr, batch_size, shuffle=True)
    val_loader   = _make_loader(X_val, y_val, batch_size, shuffle=False)

    best_val_loss = float('inf')
    best_state    = None
    no_improve    = 0

    for epoch in range(max_epochs):
        train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_auc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        if trial is not None:
            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def optuna_objective(trial, X_train_np, y_train_np, device):
    n_layers    = trial.suggest_int('n_layers', 1, 3)
    hidden_sizes = [
        trial.suggest_categorical(f'hidden_size_{i}', [32, 64, 128])
        for i in range(n_layers)
    ]
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
    lr           = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    batch_size   = trial.suggest_categorical('batch_size', [64, 128, 256])

    # One inner 80/20 stratified split per trial. The split changes with the trial.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_np, y_train_np,
        test_size=0.2, random_state=trial.number, stratify=y_train_np,
    )

    try:
        model = fit_model(
            hidden_sizes, dropout_rate, lr, weight_decay, batch_size,
            X_tr, y_tr, X_val, y_val, device,
            seed=trial.number, trial=trial,
        )
    except optuna.TrialPruned:
        raise

    val_loader = _make_loader(X_val, y_val, batch_size=256, shuffle=False)
    _, val_auc = evaluate(model, val_loader, nn.BCEWithLogitsLoss(), device)
    return val_auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    df = pd.read_csv(os.path.join(SCRIPT_DIR, '..', 'Data', 'framingham_heart_study.csv'))
    print(f"Loaded dataset: {len(df)} rows")

    # Use all 15 features with weight decay and dropout for regularisation.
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

    # ------------------------------------------------------------------
    # Cache check — skip training if pipeline.pkl exists
    # ------------------------------------------------------------------
    if os.path.exists(PIPELINE_PATH):
        artifact = joblib.load(PIPELINE_PATH)
        net = FHSNet(**artifact['model_kwargs']).to(DEVICE)
        net.load_state_dict(artifact['model_state_dict'])
        net.eval()
        wrapper = FHSNetWrapper(
            net, artifact['imputer'], artifact['scaler'],
            artifact['calibrator'], DEVICE,
        )
        print("Loaded saved pipeline.")
        print(f"Best trial params: {artifact['best_trial']}")
    else:
        # ------------------------------------------------------------------
        # Fit on the outer training set before splitting into inner folds.
        # Inner validation rows therefore influence imputation and scaling.
        # ------------------------------------------------------------------
        imputer = SimpleImputer(strategy='median')
        scaler  = StandardScaler()
        X_train_np = scaler.fit_transform(imputer.fit_transform(x_train))
        X_test_np  = scaler.transform(imputer.transform(x_test))
        y_train_np = y_train.values.astype(np.float32)

        # ------------------------------------------------------------------
        # Optuna hyperparameter search (50 trials, TPE + MedianPruner)
        # ------------------------------------------------------------------
        # No pos_weight in BCEWithLogitsLoss: weighting can shift predicted
        # probabilities. Explore sensitivity separately via threshold selection.
        print(f"\nRunning Optuna search (50 trials) on device: {DEVICE} ...")
        sampler = optuna.samplers.TPESampler(seed=42)
        pruner  = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=30)
        study   = optuna.create_study(
            direction='maximize', sampler=sampler, pruner=pruner
        )
        study.optimize(
            lambda trial: optuna_objective(trial, X_train_np, y_train_np, DEVICE),
            n_trials=50,
        )

        best = study.best_trial.params
        print(f"Best Optuna params: {best}")
        print(f"Best Optuna validation AUROC (single split): {study.best_trial.value:.4f}")

        # Reconstruct best hidden_sizes from the flat Optuna params
        best_n_layers    = best['n_layers']
        best_hidden      = [best[f'hidden_size_{i}'] for i in range(best_n_layers)]
        best_dropout     = best['dropout_rate']
        best_lr          = best['lr']
        best_wd          = best['weight_decay']
        best_batch       = best['batch_size']

        # ------------------------------------------------------------------
        # Fit one isotonic calibrator on pooled predictions from five folds.
        # Each prediction fold also guides early stopping for its model, so
        # these predictions are not independent of the fold's outcomes.
        # ------------------------------------------------------------------
        print("\nFitting OOF isotonic calibrator (5-fold) ...")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_probs  = np.zeros(len(X_train_np))
        oof_labels = y_train_np.copy()

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_np, y_train_np)):
            fold_model = fit_model(
                best_hidden, best_dropout, best_lr, best_wd, best_batch,
                X_train_np[tr_idx], y_train_np[tr_idx],
                X_train_np[val_idx], y_train_np[val_idx],
                DEVICE, seed=fold,
            )
            val_loader = _make_loader(
                X_train_np[val_idx], y_train_np[val_idx], batch_size=256, shuffle=False
            )
            fold_model.eval()
            fold_logits = []
            with torch.no_grad():
                for X_b, _ in val_loader:
                    fold_logits.append(fold_model(X_b.to(DEVICE)).cpu())
            fold_probs = torch.sigmoid(torch.cat(fold_logits)).numpy()
            oof_probs[val_idx] = fold_probs
            print(f"  Fold {fold + 1}/5 done")

        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
        calibrator.fit(oof_probs, oof_labels)

        # ------------------------------------------------------------------
        # Final model — reserve 10% of x_train for early stopping
        # ------------------------------------------------------------------
        print("\nTraining final model with a 10% early-stopping split ...")
        # Use a fixed 10% of x_train as early-stopping val for the final model
        X_final_tr, X_final_val, y_final_tr, y_final_val = train_test_split(
            X_train_np, y_train_np,
            test_size=0.1, random_state=42, stratify=y_train_np,
        )
        final_net = fit_model(
            best_hidden, best_dropout, best_lr, best_wd, best_batch,
            X_final_tr, y_final_tr, X_final_val, y_final_val,
            DEVICE, seed=42,
        )
        final_net.eval()

        wrapper = FHSNetWrapper(final_net, imputer, scaler, calibrator, DEVICE)

        # ------------------------------------------------------------------
        # Save artifact bundle
        # ------------------------------------------------------------------
        artifact = {
            'model_state_dict': final_net.state_dict(),
            'model_kwargs': {
                'input_dim':    len(features),
                'hidden_sizes': best_hidden,
                'dropout_rate': best_dropout,
            },
            'imputer':    imputer,
            'scaler':     scaler,
            'calibrator': calibrator,
            'features':   features,
            'best_trial': best,
        }
        joblib.dump(artifact, PIPELINE_PATH)
        print("Trained and saved pipeline.")

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------
    y_prob = wrapper.predict_proba(x_test)[:, 1]

    # Fictional example for demonstration only. Values follow the feature order above.
    example_patient = pd.DataFrame(
        [[0, 53, 3, 0, 0, 0, 0, 0, 0, 203, 117, 76, 24.6, 71, 89]],
        columns=features,
    )
    example_risk = wrapper.predict_proba(example_patient)[0][1]
    print(f"\nExample model output for 10-year CHD: {example_risk:.1%}")

    # ------------------------------------------------------------------
    # Discrimination
    # ------------------------------------------------------------------
    auc = roc_auc_score(y_test, y_prob)
    auc_lb, auc_ub = bootstrap_auc_ci(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    print(f"\nAUC:   {auc:.4f} (95% CI {auc_lb:.4f}–{auc_ub:.4f})")
    print(f"AP:    {auprc:.4f}  (baseline prevalence: {y_test.mean():.4f})")

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    brier = brier_score_loss(y_test, y_prob)
    ece   = expected_calibration_error(y_test.values, y_prob)
    print(f"Brier: {brier:.4f}  (lower is better; 0 = perfect)")
    print(f"ECE:   {ece:.4f}  (mean |predicted − observed| per bin, weighted by bin size)")

    # ------------------------------------------------------------------
    # ROC Curve + threshold selection
    # ------------------------------------------------------------------
    fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f} (95% CI {auc_lb:.3f}–{auc_ub:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Neural Network (MLP)')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'roc_curve.png'))
    plt.show()

    # Youden's J: equal weight to sensitivity and specificity.
    youden_idx       = np.argmax(tpr - fpr)
    youden_threshold = thresholds_roc[youden_idx]

    # Among thresholds reaching ≥80% sensitivity, maximise specificity.
    # Both thresholds are selected and evaluated on the same test outcomes.
    sens_80_mask = np.where(tpr >= 0.80)[0]
    if len(sens_80_mask):
        clinical_idx       = sens_80_mask[np.argmax(1 - fpr[sens_80_mask])]
        clinical_threshold = thresholds_roc[clinical_idx]
    else:
        clinical_threshold = youden_threshold
        print("Warning: could not achieve ≥80% sensitivity; using Youden threshold.")

    print_threshold_metrics("Youden's J",           youden_threshold,   y_test, y_prob)
    print_threshold_metrics("Target ≥80% sens", clinical_threshold, y_test, y_prob)

    # ------------------------------------------------------------------
    # Risk stratification tiers
    # ------------------------------------------------------------------
    print("\n--- Illustrative score bands (zero excluded) ---")
    bins   = [0.0, 0.10, 0.20, 1.0]
    labels = ['(0%, 10%]', '(10%, 20%]', '(20%, 100%]']
    tiers  = pd.cut(y_prob, bins=bins, labels=labels)
    y_test_arr = y_test.values
    for tier in labels:
        mask   = (tiers == tier)
        n_tier = mask.sum()
        if n_tier > 0:
            observed_rate = y_test_arr[mask].mean()
            print(f"  {tier}: n={n_tier} ({n_tier / len(y_test):.1%} of test set), "
                  f"observed CHD rate={observed_rate:.1%}")

    # ------------------------------------------------------------------
    # Precision-Recall Curve
    # ------------------------------------------------------------------
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    plt.figure()
    plt.plot(recall_vals, precision_vals, label=f'AP = {auprc:.4f}')
    plt.axhline(y_test.mean(), color='r', linestyle='--',
                label=f'No-skill baseline ({y_test.mean():.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve — Neural Network (MLP)')
    plt.legend()
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'precision_recall_curve.png'))
    plt.show()

    # ------------------------------------------------------------------
    # 5-Fold CV AUC for the uncalibrated network. Each scoring fold also
    # guides early stopping, so these are development scores.
    # Results are stored in pipeline.pkl so they are only computed once.
    # ------------------------------------------------------------------
    if 'cv_aucs' not in artifact:
        print("\nComputing 5-fold CV AUC ...")
        best_params = artifact['best_trial']
        best_n      = best_params['n_layers']
        cv_hidden   = [best_params[f'hidden_size_{i}'] for i in range(best_n)]
        cv_dropout  = best_params['dropout_rate']
        cv_lr       = best_params['lr']
        cv_wd       = best_params['weight_decay']
        cv_batch    = best_params['batch_size']

        # Fitting on all x_train lets each scoring fold influence preprocessing.
        cv_imputer = SimpleImputer(strategy='median')
        cv_scaler  = StandardScaler()
        X_cv = cv_scaler.fit_transform(cv_imputer.fit_transform(x_train))
        y_cv = y_train.values.astype(np.float32)

        skf_eval = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_aucs  = []
        for fold_i, (tr_i, val_i) in enumerate(skf_eval.split(X_cv, y_cv)):
            m = fit_model(
                cv_hidden, cv_dropout, cv_lr, cv_wd, cv_batch,
                X_cv[tr_i], y_cv[tr_i],
                X_cv[val_i], y_cv[val_i],
                DEVICE, seed=fold_i,
            )
            vl = _make_loader(X_cv[val_i], y_cv[val_i], batch_size=256, shuffle=False)
            _, fold_auc = evaluate(m, vl, nn.BCEWithLogitsLoss(), DEVICE)
            cv_aucs.append(fold_auc)

        artifact['cv_aucs'] = cv_aucs
        joblib.dump(artifact, PIPELINE_PATH)
        print(f"5-Fold CV AUC: {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}  (cached to pipeline.pkl)")
    else:
        cv_aucs = artifact['cv_aucs']
        print(f"\n5-Fold CV AUC: {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}  (from cache)")

    # ------------------------------------------------------------------
    # Calibration Curve
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Decision Curve Analysis
    # ------------------------------------------------------------------
    dca_thresh, nb_model, nb_treat_all = decision_curve_analysis(y_test_arr, y_prob)
    plt.figure()
    plt.plot(dca_thresh, nb_model,     label='Model')
    plt.plot(dca_thresh, nb_treat_all, label='Treat All', linestyle='--')
    plt.axhline(0, color='k', linestyle=':', label='Treat None')
    plt.xlabel('Risk Threshold')
    plt.ylabel('Net Benefit')
    plt.title('Decision Curve Analysis — Neural Network (MLP)')
    plt.legend()
    plt.ylim(-0.05, None)
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'decision_curve.png'))
    plt.show()

    # ------------------------------------------------------------------
    # Feature Importance (permutation, AUC drop, 20 repeats)
    # ------------------------------------------------------------------
    # permutation_importance passes x_test (DataFrame) to wrapper.predict_proba,
    # which handles the full preprocessing pipeline internally.
    perm = permutation_importance(
        wrapper, x_test, y_test,
        n_repeats=20, random_state=42, scoring='roc_auc', n_jobs=1,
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
    print(f"\nFeature Importances (permutation AUC drop, 20 repeats):")
    print(importance[['Variable', 'Importance', 'Importance (normalised)']].to_string(index=False))
    if (importance['Importance'] < 0).any():
        print("  Negative raw values mean shuffling that feature increased mean AUC on this sample.")

    plt.figure()
    plt.barh(
        importance['Variable'],
        importance['Importance (normalised)'],
        xerr=importance['Std'] / (total if total > 0 else 1),
        capsize=3,
    )
    plt.xlabel('Permutation Importance (normalised)')
    plt.title('Feature Importance — Neural Network (MLP)')
    plt.savefig(os.path.join(INTERNAL_VAL_DIR, 'feature_importance.png'), bbox_inches='tight')
    plt.show()
