"""Unit-stratified projection and clustering outputs."""

import numpy as np
import pandas as pd

from .clustering import fit_clusters
from .normalization import preprocess_sac


def explore(data, names, out, config):
    from sklearn.decomposition import PCA

    methods = config["methods"]
    reports = {}
    outputs = {method: [] for method in methods if method != "drug"}
    if not outputs:
        return reports
    strata = data.groupby(["unit_system", "acquisition_group"], sort=False, dropna=False)
    for (unit_system, acquisition), rows in strata:
        group = None if pd.isna(acquisition) else acquisition
        report = {"n_instances": len(rows), "unit_system": unit_system, "acquisition_group": group}
        reports[unit_system if group is None else f"{unit_system}/{group}"] = report
        try:
            matrix, kept, qc = preprocess_sac(
                rows[names].to_numpy(dtype=float), names, config["modules"], config["min_coverage"],
            )
        except ValueError as exc:
            report.update(status="skipped", reason=str(exc))
            continue
        report.update(qc)
        measured = np.isfinite(rows[kept]).any(axis=1).to_numpy()
        matrix = matrix[measured]
        uids = rows.loc[measured, "instance_uid"].to_numpy()
        report["n_used"] = len(matrix)
        if len(matrix) < 2:
            report.update(status="skipped", reason="INSUFFICIENT_MEASURED_INSTANCES")
            continue
        report["status"] = "ok"
        if "pca" in outputs:
            pca = PCA(n_components=min(2, *matrix.shape)).fit(matrix)
            coordinates = pca.transform(matrix)
            outputs["pca"].append(pd.DataFrame({
                "instance_uid": uids, "unit_system": unit_system, "acquisition_group": group, "PC1": coordinates[:, 0],
                "PC2": coordinates[:, 1] if coordinates.shape[1] > 1 else np.nan,
            }))
            report["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()
        if "umap" in outputs and len(matrix) >= 3:
            from umap import UMAP

            embedding = UMAP(n_components=2, n_neighbors=min(config["umap_neighbors"], len(matrix)-1),
                             random_state=config["seed"], n_jobs=1, init="random").fit_transform(matrix)
            outputs["umap"].append(pd.DataFrame({
                "instance_uid": uids, "unit_system": unit_system, "acquisition_group": group,
                "UMAP1": embedding[:, 0], "UMAP2": embedding[:, 1],
            }))
        elif "umap" in outputs:
            report["umap_skipped"] = "INSUFFICIENT_MEASURED_INSTANCES"
        if "cluster" in outputs:
            result = fit_clusters(matrix, config)
            if result is None:
                report["cluster_skipped"] = "INSUFFICIENT_DISTINCT_INSTANCES_FOR_K"
                continue
            labels, k, scores = result
            report.update(cluster_k=k, cluster_scores=scores, cluster_space="weighted_sac")
            outputs["cluster"].append(pd.DataFrame({
                "instance_uid": uids, "unit_system": unit_system, "acquisition_group": group,
                "cluster": labels,
            }))
    for method, tables in outputs.items():
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(out / f"{method}.csv", index=False)
    return reports
