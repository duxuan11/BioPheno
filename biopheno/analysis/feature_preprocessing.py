"""Feature QC and graph-analysis preprocessing for native SAC measurements."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass(frozen=True)
class PreprocessingConfig:
    scaling: str = "zscore"
    log1p: bool = True
    log1p_features: tuple[str, ...] | None = None
    min_coverage: float = 0.5
    variance_threshold: float = 1e-12
    outlier_threshold: float = 5.0
    spearman_threshold: float | None = 0.95
    balance_sac: bool = False

    def __post_init__(self):
        if self.scaling not in ("zscore", "robust"):
            raise ValueError("scaling must be zscore or robust")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        if not np.isfinite(self.variance_threshold) or self.variance_threshold < 0:
            raise ValueError("variance_threshold must be nonnegative")
        if not np.isfinite(self.outlier_threshold) or self.outlier_threshold <= 0:
            raise ValueError("outlier_threshold must be positive")
        if self.spearman_threshold is not None and not 0 < self.spearman_threshold <= 1:
            raise ValueError("spearman_threshold must be null or in (0, 1]")
        if type(self.log1p) is not bool or type(self.balance_sac) is not bool:
            raise ValueError("log1p and balance_sac must be boolean")
        if isinstance(self.log1p_features, str):
            raise ValueError("log1p_features must be a list of feature names")


@dataclass
class PreparedFeatures:
    matrix: np.ndarray
    names: list[str]
    included_rows: np.ndarray
    qc: pd.DataFrame
    events: pd.DataFrame
    correlation: pd.DataFrame
    redundant: dict
    imputed: dict
    transformations: list[str]


def _boolean_flag(flags, name):
    column = flags.get(name)
    return column.eq(False).fillna(False).to_numpy(dtype=bool) if column is not None else np.zeros(len(flags), bool)


def _cell_status(raw, feature, flags, *, lumen_enabled):
    values = raw[feature].to_numpy(dtype=float)
    missing = np.isnan(values)
    status = np.full(len(values), "", dtype=object)
    status[missing] = "unclassified_missing"
    status[np.isinf(values)] = "invalid_numeric"
    mask_bad = _boolean_flag(flags, "mask_valid")
    status[missing & mask_bad] = "not_applicable"
    unavailable = missing & ~mask_bad
    if feature.startswith(("A.", "C.")):
        roi_bad = _boolean_flag(flags, "roi_valid")
        status[unavailable & roi_bad] = "calculation_unavailable"
        unavailable &= ~roi_bad
    if feature.startswith("C.luminal."):
        if not lumen_enabled:
            status[missing] = "not_applicable"
        else:
            lumen_bad = _boolean_flag(flags, "apparent_lumen_valid")
            excluded = np.zeros(len(values), dtype=bool)
            for name in ("fragmented", "touches_border"):
                if name in flags:
                    excluded |= flags[name].eq(True).fillna(False).to_numpy(dtype=bool)
            status[unavailable & lumen_bad & excluded] = "not_applicable"
            status[unavailable & lumen_bad & ~excluded] = "calculation_unavailable"
    if feature.startswith(("A.granularity.", "C.granular.")):
        status[unavailable & _boolean_flag(flags, "particles_valid")] = "calculation_unavailable"

    # A zero count is a measurement. Only defined structural absence is marked separately.
    count_name = None
    if feature == "S.contour.defect_mean_depth":
        count_name = "S.contour.defect_count"
    elif feature.startswith(("A.granularity.", "C.granular.")):
        count_name = "A.granularity.particle_count"
    elif feature.startswith("C.luminal.") and lumen_enabled:
        count_name = "C.luminal.apparent_count"
    if count_name in raw:
        count = raw[count_name].to_numpy(dtype=float)
        status[(count == 0) & (missing | (values == 0))] = "structure_absent"
        if feature == "C.granular.mean_nearest_neighbor":
            status[missing & (count == 1)] = "not_applicable"
    if feature in ("S.contour.defect_count", "A.granularity.particle_count", "C.luminal.apparent_count"):
        status[values == 0] = "structure_absent"
    if feature in ("A.intensity.skewness", "A.intensity.kurtosis", "A.texture.glcm_correlation"):
        if "A.intensity.std" in raw:
            status[missing & raw["A.intensity.std"].eq(0).to_numpy()] = "not_applicable"
    return status


def prepare_features(raw, catalog, names, config=PreprocessingConfig(), *, flags=None, lumen_enabled=True):
    """Return a new matrix and auditable QC. Input rows and raw measurements are never modified."""
    if not names or len(raw) < 2:
        raise ValueError("At least two instances and one selected feature are required")
    if not raw.index.is_unique:
        raise ValueError("Raw measurement instance IDs must be unique")
    if len(set(names)) != len(names) or set(names) - (set(raw) & set(catalog)):
        raise ValueError("Selected features must be unique and available in the matrix and catalog")
    if flags is None:
        flags = pd.DataFrame(index=raw.index)
    if not raw.index.equals(flags.index):
        raise ValueError("QC flags and raw measurements must have the same row identity and order")
    configured = config.log1p_features
    if configured is not None and set(configured) - set(catalog):
        raise ValueError("log1p_features contains unregistered features")
    transformed, summaries, events = {}, [], []
    transformations = []
    selected = set(names)
    for name in (column for column in catalog if column in raw):
        values = raw[name].to_numpy(dtype=float, copy=True)
        state = _cell_status(raw, name, flags, lumen_enabled=lumen_enabled)
        valid = np.isfinite(values)
        observed = values[valid]
        outliers = np.zeros(len(raw), dtype=bool)
        if observed.size:
            median = np.median(observed)
            mad = np.median(np.abs(observed - median))
            spread = mad * 1.4826
            if spread == 0:
                q1, q3 = np.percentile(observed, (25, 75))
                spread = (q3 - q1) / 1.349
            distance = np.abs(observed - median)
            if spread > 0:
                outliers[valid] = distance > config.outlier_threshold * spread
        for reason in ("invalid_numeric", "unclassified_missing", "not_applicable",
                       "calculation_unavailable", "structure_absent", "outlier"):
            match = outliers if reason == "outlier" else state == reason
            if match.any():
                events.append(pd.DataFrame({"instance_uid": raw.index[match], "feature": name, "status": reason}))
        variance = float(observed.var()) if len(observed) else np.nan
        decision = "retained"
        if name not in selected:
            decision = "excluded_by_selection"
        elif valid.mean() < config.min_coverage or valid.sum() < 2:
            decision = "low_coverage"
        elif variance <= config.variance_threshold:
            decision = "low_variance"
        else:
            use_log = config.log1p and (name in configured if configured is not None
                                        else catalog[name].get("default_transform") == "log1p")
            if use_log and (observed < 0).any():
                raise ValueError(f"Log1p requires nonnegative observations: {name}")
            values[~valid] = np.nan
            if use_log:
                values = np.log1p(values)
                transformations.append(name)
            if np.nanvar(values) <= config.variance_threshold:
                decision = "low_variance_after_transform"
            else:
                transformed[name] = values
        summaries.append({
            "feature": name, "observed": int(valid.sum()), "missing_nan": int(raw[name].isna().sum()),
            "inf": int(np.isinf(raw[name]).sum()), "coverage": float(valid.mean()), "variance": variance,
            "outliers": int(outliers.sum()), "decision": decision,
        })
    frame = pd.DataFrame({name: transformed[name] for name in names if name in transformed}, index=raw.index)
    if frame.empty:
        raise ValueError("No features passed the configured coverage and variance checks")
    used_for_scaling = frame.notna().any(axis=1)
    filled = frame.loc[used_for_scaling].fillna(frame.median())
    scaler = StandardScaler() if config.scaling == "zscore" else RobustScaler()
    scaled = pd.DataFrame(scaler.fit_transform(filled), index=filled.index, columns=frame.columns)
    # Correlations use pairwise observed values only. Imputed values cannot create correlations.
    correlation = frame.corr(method="spearman", min_periods=3)
    retained, redundant = [], {}
    for name in frame:
        for kept in retained:
            rho = correlation.at[kept, name]
            if config.spearman_threshold is not None and abs(rho) >= config.spearman_threshold:
                redundant[name] = {"retained_feature": kept, "rho": float(rho)}
                break
        else:
            retained.append(name)
    included_rows = frame[retained].notna().any(axis=1).to_numpy()
    matrix = scaled.loc[raw.index[included_rows], retained].to_numpy(copy=True)
    if config.balance_sac:
        categories = np.array([catalog[name]["category"] for name in retained])
        for category in dict.fromkeys(categories):
            columns = categories == category
            matrix[:, columns] /= np.sqrt(columns.sum())
    qc = pd.DataFrame(summaries).set_index("feature")
    if redundant:
        qc.loc[list(redundant), "decision"] = "redundant"
    return PreparedFeatures(
        matrix, retained, included_rows, qc,
        pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=("instance_uid", "feature", "status")),
        correlation, redundant, frame.loc[included_rows, retained].isna().sum().to_dict(),
        [name for name in transformations if name in retained],
    )
