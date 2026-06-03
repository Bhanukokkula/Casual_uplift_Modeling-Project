"""T-Learner and X-Learner uplift model wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier, XGBRegressor

from src.config import Config
from src.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class _TLearnerModels:
    mu1: XGBClassifier
    mu0: XGBClassifier


@dataclass
class _XLearnerModels:
    mu1: XGBClassifier
    mu0: XGBClassifier
    tau1: XGBRegressor
    tau0: XGBRegressor


@dataclass
class UpliftModelResult:
    """Trained uplift model and its CATE predictions on the held-out test set.

    Attributes
    ----------
    model_name : str
        ``"T-Learner"`` or ``"X-Learner"``.
    cate_test : np.ndarray
        Predicted CATE for each unit in the test set, shape ``(n_test,)``.
    treatment_test : pd.Series
        Treatment indicator for test set units.
    y_test : pd.Series
        Observed outcome for test set units.
    best_params : dict
        Best hyperparameters found during grid search.
    feature_importances : Optional[pd.Series]
        Feature importances from the treatment-arm model.
    _models : object
        Internal — fitted model objects (not serialised by default).
    """

    model_name: str
    cate_test: np.ndarray
    treatment_test: pd.Series
    y_test: pd.Series
    best_params: dict
    feature_importances: Optional[pd.Series] = None
    _models: object = field(default=None, repr=False)


def train_test_split_stratified(
    df: pd.DataFrame,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split *df* into train and test sets, stratifying on treatment × outcome.

    Parameters
    ----------
    df : pd.DataFrame
        Full labelled dataset.
    cfg : Config

    Returns
    -------
    train_df, test_df : tuple[pd.DataFrame, pd.DataFrame]
    """
    strat = (
        df[cfg.data.treatment_col].astype(str)
        + "_"
        + df[cfg.data.outcome_col].astype(str)
    )
    train_df, test_df = train_test_split(
        df,
        test_size=cfg.uplift.test_size,
        stratify=strat,
        random_state=cfg.seed,
    )
    logger.info("Train/test split: %d train, %d test", len(train_df), len(test_df))
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def grid_search_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict,
    seed: int = 42,
    n_splits: int = 3,
    is_regressor: bool = False,
) -> tuple[XGBClassifier | XGBRegressor, dict]:
    """Run a manual grid search over XGBoost hyperparameters.

    Uses stratified k-fold CV on ROC-AUC (classifier) or neg-MSE (regressor).

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    param_grid : dict
        Keys: ``n_estimators``, ``max_depth``, ``learning_rate``.
    seed : int
    n_splits : int
    is_regressor : bool

    Returns
    -------
    best_model : XGBClassifier | XGBRegressor
    best_params : dict
    """
    combos = list(product(param_grid["n_estimators"], param_grid["max_depth"], param_grid["learning_rate"]))

    best_score = -np.inf
    best_params: dict = {}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed) if not is_regressor else n_splits

    for n_est, depth, lr in combos:
        params = dict(
            n_estimators=n_est,
            max_depth=depth,
            learning_rate=lr,
            subsample=param_grid.get("subsample", 0.8),
            colsample_bytree=param_grid.get("colsample_bytree", 0.8),
            random_state=seed,
            n_jobs=1,
            eval_metric="logloss" if not is_regressor else "rmse",
            verbosity=0,
        )

        if is_regressor:
            model = XGBRegressor(**params)
            scoring = "neg_mean_squared_error"
            cv_obj = n_splits
        else:
            model = XGBClassifier(**params)
            scoring = "roc_auc"
            cv_obj = cv

        scores = cross_val_score(model, X_train, y_train, cv=cv_obj, scoring=scoring, n_jobs=1)
        mean_score = scores.mean()

        if mean_score > best_score:
            best_score = mean_score
            best_params = {"n_estimators": n_est, "max_depth": depth, "learning_rate": lr}

    logger.info("Best params: %s (CV score: %.4f)", best_params, best_score)

    final_params = dict(
        **best_params,
        subsample=param_grid.get("subsample", 0.8),
        colsample_bytree=param_grid.get("colsample_bytree", 0.8),
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    if is_regressor:
        best_model = XGBRegressor(**final_params)
    else:
        final_params["eval_metric"] = "logloss"
        scale_pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
        final_params["scale_pos_weight"] = scale_pos_weight
        best_model = XGBClassifier(**final_params)
    best_model.fit(X_train, y_train)
    return best_model, best_params


def _build_param_grid(cfg: Config) -> dict:
    xgb = cfg.uplift.xgboost
    return {
        "n_estimators": xgb.n_estimators,
        "max_depth": xgb.max_depth,
        "learning_rate": xgb.learning_rate,
        "subsample": xgb.subsample,
        "colsample_bytree": xgb.colsample_bytree,
    }


def fit_t_learner(
    X_train: pd.DataFrame,
    treatment_train: pd.Series,
    y_train: pd.Series,
    cfg: Config,
) -> UpliftModelResult:
    """Fit a T-Learner: separate XGBoost classifiers for treated and control.

    CATE is estimated as μ̂₁(x) − μ̂₀(x).

    Parameters
    ----------
    X_train : pd.DataFrame
    treatment_train : pd.Series
    y_train : pd.Series
    cfg : Config

    Returns
    -------
    UpliftModelResult
        ``cate_test`` is empty — call ``predict_cate`` for the test set.
    """
    param_grid = _build_param_grid(cfg)

    mask1 = treatment_train.values == 1
    mask0 = treatment_train.values == 0

    logger.info("T-Learner: fitting μ̂₁ on %d treated samples", mask1.sum())
    mu1, best1 = grid_search_xgboost(X_train[mask1], y_train[mask1], param_grid, seed=cfg.seed)

    logger.info("T-Learner: fitting μ̂₀ on %d control samples", mask0.sum())
    mu0, _ = grid_search_xgboost(X_train[mask0], y_train[mask0], param_grid, seed=cfg.seed)

    importances = pd.Series(
        mu1.feature_importances_, index=X_train.columns, name="importance"
    ).sort_values(ascending=False)

    return UpliftModelResult(
        model_name="T-Learner",
        cate_test=np.array([]),
        treatment_test=pd.Series(dtype=int),
        y_test=pd.Series(dtype=int),
        best_params=best1,
        feature_importances=importances,
        _models=_TLearnerModels(mu1=mu1, mu0=mu0),
    )


def fit_x_learner(
    X_train: pd.DataFrame,
    treatment_train: pd.Series,
    y_train: pd.Series,
    propensity_scores_train: np.ndarray,
    cfg: Config,
) -> UpliftModelResult:
    """Fit an X-Learner with propensity-score weighting.

    Stage 1: fit μ̂₀, μ̂₁ (as in T-Learner).
    Stage 2: impute individual treatment effects, fit τ̂₀, τ̂₁.
    Stage 3: combine τ̂(x) = g(x)τ̂₁(x) + (1−g(x))τ̂₀(x).

    Parameters
    ----------
    X_train : pd.DataFrame
    treatment_train : pd.Series
    y_train : pd.Series
    propensity_scores_train : np.ndarray
        P(T=1 | X) for training units.
    cfg : Config

    Returns
    -------
    UpliftModelResult
    """
    param_grid = _build_param_grid(cfg)

    mask1 = treatment_train.values == 1
    mask0 = treatment_train.values == 0

    # Stage 1
    logger.info("X-Learner stage 1: fitting μ̂₁ and μ̂₀")
    mu1, best1 = grid_search_xgboost(X_train[mask1], y_train[mask1], param_grid, seed=cfg.seed)
    mu0, _ = grid_search_xgboost(X_train[mask0], y_train[mask0], param_grid, seed=cfg.seed)

    # Stage 2: imputed treatment effects
    D1 = y_train.values[mask1].astype(float) - mu0.predict_proba(X_train[mask1])[:, 1]
    D0 = mu1.predict_proba(X_train[mask0])[:, 1] - y_train.values[mask0].astype(float)

    logger.info("X-Learner stage 2: fitting τ̂₁ and τ̂₀")
    tau1, _ = grid_search_xgboost(
        X_train[mask1], pd.Series(D1), param_grid, seed=cfg.seed, is_regressor=True
    )
    tau0, _ = grid_search_xgboost(
        X_train[mask0], pd.Series(D0), param_grid, seed=cfg.seed, is_regressor=True
    )

    importances = pd.Series(
        mu1.feature_importances_, index=X_train.columns, name="importance"
    ).sort_values(ascending=False)

    return UpliftModelResult(
        model_name="X-Learner",
        cate_test=np.array([]),
        treatment_test=pd.Series(dtype=int),
        y_test=pd.Series(dtype=int),
        best_params=best1,
        feature_importances=importances,
        _models=_XLearnerModels(mu1=mu1, mu0=mu0, tau1=tau1, tau0=tau0),
    )


def predict_cate(
    model_result: UpliftModelResult,
    X_test: pd.DataFrame,
    treatment_test: pd.Series,
    y_test: pd.Series,
    propensity_scores_test: Optional[np.ndarray] = None,
) -> UpliftModelResult:
    """Produce CATE predictions on the test set and return an updated result.

    Parameters
    ----------
    model_result : UpliftModelResult
        Result from ``fit_t_learner`` or ``fit_x_learner``.
    X_test : pd.DataFrame
    treatment_test : pd.Series
    y_test : pd.Series
    propensity_scores_test : np.ndarray, optional
        Required for X-Learner; ignored for T-Learner.

    Returns
    -------
    UpliftModelResult
        Updated with ``cate_test``, ``treatment_test``, ``y_test``.
    """
    models = model_result._models

    if isinstance(models, _TLearnerModels):
        cate = models.mu1.predict_proba(X_test)[:, 1] - models.mu0.predict_proba(X_test)[:, 1]

    elif isinstance(models, _XLearnerModels):
        if propensity_scores_test is None:
            raise ValueError("propensity_scores_test required for X-Learner prediction")
        tau1_pred = models.tau1.predict(X_test)
        tau0_pred = models.tau0.predict(X_test)
        g = propensity_scores_test
        cate = g * tau1_pred + (1 - g) * tau0_pred

    else:
        raise TypeError(f"Unknown model type: {type(models)}")

    import dataclasses
    return dataclasses.replace(
        model_result,
        cate_test=cate,
        treatment_test=treatment_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )
