"""SAC-specific analysis preprocessing."""

import numpy as np

def preprocess_sac(X, names, modules, min_coverage):
    from sklearn.preprocessing import StandardScaler

    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if not modules or set(modules) - {"S", "A", "C"}:
        raise ValueError("Select at least one analysis module from S, A, C")
    columns, kept, measured = [], [], []
    missing, constant, imputed, excluded = [], [], {}, []
    for name, column in zip(names, X.T, strict=True):
        valid = np.isfinite(column)
        if name[0] not in modules:
            excluded.append(name)
        elif valid.mean() < min_coverage:
            missing.append(name)
        elif np.ptp(column[valid]) == 0:
            constant.append(name)
        else:
            columns.append(np.where(valid, column, np.median(column[valid])))
            kept.append(name)
            measured.append(valid)
            if not valid.all():
                imputed[name] = int((~valid).sum())
    if not columns:
        raise ValueError("所选 SAC 模块没有满足覆盖率与方差要求的列")
    matrix = StandardScaler().fit_transform(np.column_stack(columns))
    sets = np.array([name[0] for name in kept])
    groups = np.array([name.rsplit(".", 1)[0] for name in kept])
    for category in dict.fromkeys(sets):
        group_names = set(groups[sets == category])
        for group in group_names:
            subset = groups == group
            matrix[:, subset] /= np.sqrt(len(group_names) * subset.sum())
    info = {
        "feature_system": "SAC", "selected_modules": list(modules),
        "n_features_in": len(names), "n_features_out": len(kept),
        "min_coverage": min_coverage, "excluded_by_selection": excluded,
        "dropped_low_coverage": missing, "dropped_constant": constant,
        "median_imputed_cells_by_feature": imputed,
        "n_rows_without_selected_measurements": int((~np.any(measured, axis=0)).sum()),
    }
    return matrix, kept, info

