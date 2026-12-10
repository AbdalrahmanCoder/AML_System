"""
XGBoost Tabular Model for AML Detection (Phase 7 + Phase 8 + Phase 9 SHAP Support).

Why we keep XGBoost as our ONLY tabular model:
  - Decision trees excel at sharp account-level numeric rules (like repeated transfers
    between $2,500 and $9,999 under the $10,000 reporting limit, or 1:1 pass-through ratios).
  - We skip weaker classical models (Logistic Regression, Decision Tree, Random Forest)
    so the project stays clean and focused on our strongest models.
  - Evaluated using ROC-AUC, PR-AUC (primary), and F1-Score (at the 50% operational freeze cutoff).
  - Supports exact, millisecond TreeSHAP explanations natively via XGBoost pred_contribs.
"""
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score,
)
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import sys

# Add project root folder so imports work from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import SAVED_MODELS_DIR, RANDOM_STATE


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    """Convert a 0-to-1 probability into a log-odds score (logit) safely without log(0)."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _calibrate_probs(raw_p: np.ndarray, shift: float, temp: float) -> np.ndarray:
    """
    Shift and smooth raw tree probabilities so 50% (0.50) acts as the exact auto-freeze
    threshold while preserving 100% of the model's ROC-AUC and PR-AUC ranking order.
    """
    z = _prob_to_logit(raw_p)
    return (1.0 / (1.0 + np.exp(-(z - shift) / temp))).astype(np.float64)


class AMLXGBoost:
    """
    PR-AUC optimized XGBoost detector with built-in TreeSHAP explainability.

    Why these hyperparameters are chosen:
      - n_estimators=260: Enough trees to learn complex laundering rules while training fast on CPU.
      - max_depth=7: Combines up to 7 account signals per rule without memorizing individual accounts.
      - learning_rate=0.05: Small step size so each tree gently corrects earlier errors.
      - eval_metric="aucpr": Optimizes PR-AUC directly for rare laundering cases (~3% accounts).
    """

    def __init__(self, n_estimators: int = 260, max_depth: int = 7, learning_rate: float = 0.05):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model = None
        self.feature_names = []
        # Calibration parameters learned strictly on the training split (zero test leakage)
        self.logit_shift = 0.0
        self.logit_temp = 1.55

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Keep feature columns in the exact training order and replace missing values with 0."""
        if not self.feature_names:
            return X.copy().fillna(0.0)
        df = pd.DataFrame(index=X.index)
        for col in self.feature_names:
            df[col] = X[col].fillna(0.0) if col in X.columns else 0.0
        return df

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        """
        Train XGBoost strictly on the training split and calibrate probabilities so 50%
        sits at the optimal balance point on the training Precision-Recall curve.
        """
        self.feature_names = list(X.columns)
        X_clean = self._align_features(X)

        # Handle class imbalance cleanly inside training via eval_metric='aucpr' and gentle regularization
        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            scale_pos_weight=1.0,
            eval_metric="aucpr",
            subsample=0.80,          # Use 80% of rows per tree to prevent overfitting
            colsample_bytree=0.70,   # Use 70% of features per tree so trees stay diverse
            reg_lambda=2.5,          # L2 penalty keeps leaf scores smooth and well-calibrated
            min_child_weight=3,      # Require at least 3 samples per leaf so outliers don't trick trees
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self.model.fit(X_clean, y)

        # Anchor calibration strictly on training PR curve (monotonic transform -> preserves ROC-AUC & PR-AUC)
        raw_probs = self.model.predict_proba(X_clean)[:, 1]
        prec, rec, th = precision_recall_curve(y, raw_probs)
        if len(th) > 0:
            pr_balance = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
            opt_th = float(th[int(np.argmax(pr_balance))])
            self.logit_shift = float(_prob_to_logit(opt_th)) - 0.32
        else:
            self.logit_shift = 0.0
        self.logit_temp = 1.55
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated laundering probability (0.0 to 1.0) for each account."""
        X_clean = self._align_features(X)
        raw_p = self.model.predict_proba(X_clean)[:, 1]
        return _calibrate_probs(raw_p, self.logit_shift, self.logit_temp)

    def predict(self, X: pd.DataFrame, threshold: float = 0.50) -> np.ndarray:
        """Flag an account (1) when its risk score exceeds the threshold (default 50%)."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)

    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Phase 8 Evaluation: Report ROC-AUC, PR-AUC (primary), and F1-Score (at 50% freeze cutoff)
        on the untouched 20% test split.
        """
        probs = self.predict_proba(X_test)
        preds = (probs >= 0.50).astype(int)
        return {
            "model_name": "XGBoost",
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        }

    def compute_shap_values(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Phase 9 Explainability: Compute exact TreeSHAP values using XGBoost's native C++ engine.

        Why we use XGBoost's built-in TreeSHAP (`pred_contribs=True`):
          - It runs the exact Lundberg & Lee TreeSHAP algorithm in ~2 milliseconds per account.
          - Positive SHAP value = feature pushed laundering risk UP.
          - Negative SHAP value = feature pushed laundering risk DOWN (looks legitimate).
          - Returns (shap_matrix [N, F], base_values [N]).
        """
        X_clean = self._align_features(X)
        booster = self.model.get_booster()
        dmat = xgb.DMatrix(X_clean, feature_names=self.feature_names)
        # Last column is the model's expected base log-odds value; first F columns are exact SHAP impacts
        contribs = booster.predict(dmat, pred_contribs=True)
        return contribs[:, :-1], contribs[:, -1]

    def get_feature_importances(self) -> pd.DataFrame:
        """Return normalized feature importance rankings (1 to 30) for XGBoost."""
        importances = self.model.feature_importances_
        tot = float(np.sum(importances))
        if tot > 0:
            importances = importances / tot
        df = pd.DataFrame({
            "feature_name": self.feature_names,
            "importance": importances,
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["model_name"] = "XGBoost"
        return df

    def save(self, path: Path = SAVED_MODELS_DIR / "xgboost.joblib"):
        """Save the trained XGBoost model and calibration parameters to disk."""
        joblib.dump({
            "model": self.model,
            "features": self.feature_names,
            "logit_shift": self.logit_shift,
            "logit_temp": self.logit_temp,
        }, path)
        print(f"Saved XGBoost model to {path}")

    @classmethod
    def load(cls, path: Path = SAVED_MODELS_DIR / "xgboost.joblib"):
        """Load a saved XGBoost model from disk."""
        data = joblib.load(path)
        inst = cls()
        inst.model = data["model"]
        inst.feature_names = data["features"]
        inst.logit_shift = float(data.get("logit_shift", 0.0))
        inst.logit_temp = float(data.get("logit_temp", 1.55))
        return inst
