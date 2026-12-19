from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from phase2_prepare import FEATURE_COLUMNS


class ConstantBinary:
    def __init__(self, probability: float):
        self.probability = float(np.clip(probability, 0.0, 1.0))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ConstantBinary":
        return self

    def predict_positive_probability(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.probability, dtype="float64")


class ConstantRegression:
    def __init__(self, value: float):
        self.value = max(0.0, float(value))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ConstantRegression":
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value, dtype="float64")


def _dependencies():
    try:
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise RuntimeError("Install Phase 3 dependencies with `.venv/bin/python -m pip install -r requirements.txt`") from exc
    return DummyClassifier, DummyRegressor, RandomForestClassifier, RandomForestRegressor, SimpleImputer, XGBClassifier, XGBRegressor


@dataclass
class ModelBundle:
    family: str
    params: dict[str, Any]
    feature_columns: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    imputer: Any = None
    long_classifier: Any = None
    short_classifier: Any = None
    adverse_regressor: Any = None
    favorable_regressor: Any = None
    fitted: bool = False
    device: str = "cpu"
    n_jobs: int = 1
    _imputer_medians: np.ndarray | None = None

    def fit(self, frame: pd.DataFrame) -> "ModelBundle":
        if self.family not in {"xgboost", "random_forest", "baseline"}:
            raise ValueError(f"Unsupported model family: {self.family}")
        required = set(self.feature_columns) | {
            "target_direction", "target_adverse_excursion", "target_favorable_excursion",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"Training data is missing columns: {missing}")
        if frame.empty:
            raise ValueError("Cannot fit a model on an empty training frame")
        DummyClassifier, DummyRegressor, RFC, RFR, SimpleImputer, XGBC, XGBR = _dependencies()
        x_frame = _numeric_features(frame, self.feature_columns)
        # This imputer is fit on this training fold only and is reused for its
        # validation rows; it is never fit on holdout data.
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x = np.ascontiguousarray(self.imputer.fit_transform(x_frame), dtype=np.float32)
        self._imputer_medians = np.asarray(self.imputer.statistics_, dtype=np.float32)
        direction = pd.to_numeric(frame["target_direction"], errors="coerce").fillna(0).to_numpy(dtype="int8")
        active = direction != 0
        adverse_y = pd.to_numeric(frame["target_adverse_excursion"], errors="coerce").to_numpy(dtype="float64")
        favorable_y = pd.to_numeric(frame["target_favorable_excursion"], errors="coerce").to_numpy(dtype="float64")

        self.long_classifier = self._classifier(x, (direction == 1).astype("int8"), DummyClassifier, RFC, XGBC)
        self.short_classifier = self._classifier(x, (direction == -1).astype("int8"), DummyClassifier, RFC, XGBC)
        reg_mask = active & np.isfinite(adverse_y) & np.isfinite(favorable_y)
        if int(reg_mask.sum()) < 2:
            raise ValueError("Training fold has fewer than two directional excursion labels")
        self.adverse_regressor = self._regressor(x[reg_mask], adverse_y[reg_mask], DummyRegressor, RFR, XGBR)
        self.favorable_regressor = self._regressor(x[reg_mask], favorable_y[reg_mask], DummyRegressor, RFR, XGBR)
        self.fitted = True
        return self

    def _transform_features_array(self, frame: pd.DataFrame) -> np.ndarray:
        x_raw = _numeric_features_array(frame, self.feature_columns)
        if self._imputer_medians is None and self.imputer is not None and hasattr(self.imputer, "statistics_"):
            self._imputer_medians = np.asarray(self.imputer.statistics_, dtype=np.float32)
        if self._imputer_medians is not None and x_raw.shape[1] == self._imputer_medians.shape[0]:
            medians = self._imputer_medians
            nan_mask = np.isnan(x_raw)
            if nan_mask.any():
                # Fill NaNs with training-fold medians (exact SimpleImputer(keep_empty_features=True) behavior).
                col_idx = np.nonzero(nan_mask)[1]
                x_raw = x_raw.copy()
                x_raw[nan_mask] = np.where(np.isfinite(medians[col_idx]), medians[col_idx], 0.0)
            return np.ascontiguousarray(x_raw, dtype=np.float32)
        return np.ascontiguousarray(self.imputer.transform(_numeric_features(frame, self.feature_columns)), dtype=np.float32)

    def predict_arrays(
        self,
        frame: pd.DataFrame,
        *,
        opportunity_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fast array-returning prediction path avoiding output DataFrame overhead."""
        if not self.fitted or self.imputer is None:
            raise RuntimeError("ModelBundle must be fitted before prediction")
        x = self._transform_features_array(frame)
        p_long = _positive_probability(self.long_classifier, x)
        p_short = _positive_probability(self.short_classifier, x)
        quality = np.maximum(p_long, p_short)
        direction = np.where(p_long >= p_short, 1, -1).astype("int8")
        direction[quality < opportunity_threshold] = 0
        # Only run regression estimators on rows that actually pass threshold
        # when using a large batch — massive speedup on selective models!
        n = len(x)
        active = direction != 0
        adverse = np.zeros(n, dtype="float64")
        favorable = np.zeros(n, dtype="float64")
        if active.all():
            adverse = np.maximum(0.0, np.asarray(self.adverse_regressor.predict(x), dtype="float64"))
            favorable = np.maximum(0.0, np.asarray(self.favorable_regressor.predict(x), dtype="float64"))
        elif active.any():
            x_active = x[active]
            adverse[active] = np.maximum(0.0, np.asarray(self.adverse_regressor.predict(x_active), dtype="float64"))
            favorable[active] = np.maximum(0.0, np.asarray(self.favorable_regressor.predict(x_active), dtype="float64"))
        return direction, p_long, p_short, quality, adverse, favorable

    def predict(self, frame: pd.DataFrame, *, opportunity_threshold: float) -> pd.DataFrame:
        if not self.fitted or self.imputer is None:
            raise RuntimeError("ModelBundle must be fitted before prediction")
        x = self._transform_features_array(frame)
        p_long = _positive_probability(self.long_classifier, x)
        p_short = _positive_probability(self.short_classifier, x)
        quality = np.maximum(p_long, p_short)
        direction = np.where(p_long >= p_short, 1, -1).astype("int8")
        direction[quality < opportunity_threshold] = 0
        adverse = np.maximum(0.0, np.asarray(self.adverse_regressor.predict(x), dtype="float64"))
        favorable = np.maximum(0.0, np.asarray(self.favorable_regressor.predict(x), dtype="float64"))
        return pd.DataFrame({
            "direction": direction,
            "probability_long": p_long,
            "probability_short": p_short,
            "opportunity_probability": quality,
            "proposed_adverse_fraction": adverse,
            "proposed_favorable_fraction": favorable,
        }, index=frame.index)

    def _effective_n_jobs(self) -> int:
        return max(1, int(self.n_jobs))

    def _effective_xgb_device(self) -> str:
        return str(self.device or "cpu")

    def _classifier(self, x, y, DummyClassifier, RFC, XGBC):
        labels, counts = np.unique(y, return_counts=True)
        if len(labels) == 1:
            return ConstantBinary(float(labels[0]))
        if self.family == "baseline":
            estimator = DummyClassifier(strategy="prior")
        elif self.family == "random_forest":
            estimator = RFC(
                n_estimators=int(self.params.get("n_estimators", 64)),
                max_depth=self.params.get("max_depth", 6),
                min_samples_leaf=int(self.params.get("min_samples_leaf", 100)),
                class_weight="balanced_subsample", n_jobs=self._effective_n_jobs(),
                random_state=int(self.params.get("random_state", 37)),
            )
        else:
            device = self._effective_xgb_device()
            # Benchmark-verified: XGBoost CPU hist with high thread counts on
            # 50k-200k row shallow trees suffers severe OpenMP contention (47x
            # slowdown at 12t vs 1t). Parallelize independent XGBoost jobs
            # across workers/GPUs instead of oversubscribing threads inside one fit.
            xgb_jobs = 1 if device.startswith("cuda") else min(self._effective_n_jobs(), 2)
            estimator = XGBC(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=int(self.params.get("n_estimators", 100)),
                max_depth=int(self.params.get("max_depth", 4)),
                learning_rate=float(self.params.get("learning_rate", 0.05)),
                subsample=float(self.params.get("subsample", 1.0)),
                colsample_bytree=float(self.params.get("colsample_bytree", 0.8)),
                reg_lambda=float(self.params.get("reg_lambda", 2.0)),
                tree_method="hist", device=device, n_jobs=xgb_jobs,
                random_state=int(self.params.get("random_state", 37)),
            )
        estimator.fit(x, y)
        return estimator

    def _regressor(self, x, y, DummyRegressor, RFR, XGBR):
        if self.family == "baseline":
            estimator = DummyRegressor(strategy="median")
        elif self.family == "random_forest":
            estimator = RFR(
                n_estimators=int(self.params.get("n_estimators", 64)),
                max_depth=self.params.get("max_depth", 6),
                min_samples_leaf=int(self.params.get("min_samples_leaf", 100)),
                n_jobs=self._effective_n_jobs(), random_state=int(self.params.get("random_state", 37)),
            )
        else:
            device = self._effective_xgb_device()
            xgb_jobs = 1 if device.startswith("cuda") else min(self._effective_n_jobs(), 2)
            estimator = XGBR(
                objective="reg:squarederror",
                n_estimators=int(self.params.get("n_estimators", 100)),
                max_depth=int(self.params.get("max_depth", 4)),
                learning_rate=float(self.params.get("learning_rate", 0.05)),
                subsample=float(self.params.get("subsample", 1.0)),
                colsample_bytree=float(self.params.get("colsample_bytree", 0.8)),
                reg_lambda=float(self.params.get("reg_lambda", 2.0)),
                tree_method="hist", device=device, n_jobs=xgb_jobs,
                random_state=int(self.params.get("random_state", 37)),
            )
        estimator.fit(x, y)
        return estimator


def _numeric_features_array(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Feature frame missing model inputs: {missing}")
    n_rows = len(frame)
    n_cols = len(columns)
    out = np.empty((n_rows, n_cols), dtype=np.float32)
    for idx, column in enumerate(columns):
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series.dtype):
            arr = series.to_numpy(dtype=np.float32, na_value=np.nan)
        else:
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
        out[:, idx] = arr
    out[~np.isfinite(out)] = np.nan
    return out


def _numeric_features(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Feature frame missing model inputs: {missing}")
    x = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan)


def _positive_probability(estimator: Any, x: np.ndarray) -> np.ndarray:
    if isinstance(estimator, ConstantBinary):
        return estimator.predict_positive_probability(x)
    probabilities = estimator.predict_proba(x)
    classes = np.asarray(estimator.classes_)
    indices = np.flatnonzero(classes == 1)
    if len(indices) == 0:
        return np.zeros(len(x), dtype="float64")
    return np.asarray(probabilities[:, indices[0]], dtype="float64")


def propose_levels(
    direction: int,
    entry_price: float,
    predicted_adverse_fraction: float,
    predicted_favorable_fraction: float,
    *,
    stop_multiplier: float,
    take_profit_multiplier: float,
    minimum_stop_fraction: float,
    maximum_stop_fraction: float,
) -> dict[str, float | None]:
    """Convert model excursion predictions into directional stop/target prices."""
    if direction not in {-1, 1} or not np.isfinite(entry_price) or entry_price <= 0:
        return {"stop_loss": None, "take_profit": None}
    inputs = (predicted_adverse_fraction, predicted_favorable_fraction, stop_multiplier, take_profit_multiplier, minimum_stop_fraction, maximum_stop_fraction)
    if not all(np.isfinite(value) for value in inputs) or min(inputs) < 0 or maximum_stop_fraction < minimum_stop_fraction:
        return {"stop_loss": None, "take_profit": None}
    stop_fraction = float(np.clip(predicted_adverse_fraction * stop_multiplier, minimum_stop_fraction, maximum_stop_fraction))
    take_fraction = float(predicted_favorable_fraction * take_profit_multiplier)
    if direction == 1:
        return {"stop_loss": entry_price * (1 - stop_fraction), "take_profit": entry_price * (1 + take_fraction)}
    return {"stop_loss": entry_price * (1 + stop_fraction), "take_profit": entry_price * (1 - take_fraction)}
