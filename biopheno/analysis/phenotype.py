"""Run and cache shared-space SAC phenotype analysis from a saved extraction."""

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from biopheno.extract import artifact_directory, file_sha256
from biopheno.manifest import read_json, resolve_input, write_json
from biopheno.sac import SACConfig, feature_catalog

from .feature_preprocessing import PreprocessingConfig, prepare_features
from .feature_selection import select_features
from .phenotype_clustering import GraphConfig, cluster_phenotypes

_ARTIFACT_KEYS = ("features", "instances", "validity", "catalog")
_CACHE_VERSION = 2


def _source(feature_run):
    path = Path(feature_run).resolve()
    if path.is_dir():
        path = path / "run.json"
    run = read_json(path)
    artifacts = {name: resolve_input(path.parent, run["artifacts"][name]) for name in _ARTIFACT_KEYS}
    return path, run, artifacts


def load_phenotype_inputs(feature_run, unit_system=None):
    """Load feature and QC tables without changing source artifacts."""
    _, run, artifacts = _source(feature_run)
    ids = pd.read_csv(artifacts["instances"], dtype={"instance_uid": str, "image_id": str},
                      keep_default_na=False).set_index("instance_uid")
    raw = pd.read_csv(artifacts["features"], dtype={"instance_uid": str}).set_index("instance_uid")
    flags = pd.read_csv(artifacts["validity"], dtype={"instance_uid": str}).set_index("instance_uid")
    if (len(ids) != run["n_instances"] or not ids.index.is_unique
            or not ids.index.equals(raw.index) or not ids.index.equals(flags.index)):
        raise ValueError("Instances, features and QC flags must match the saved extraction row identities")
    units = set(ids["unit_system"])
    if unit_system is None:
        if len(units) != 1:
            raise ValueError(f"Select unit_system explicitly for this run: {', '.join(sorted(units)) or 'no instances'}")
        unit_system = next(iter(units))
    if unit_system not in units:
        raise ValueError(f"Unavailable unit_system: {unit_system}")
    selected = ids["unit_system"].eq(unit_system)
    metadata = read_json(artifacts["catalog"])[unit_system]
    # Older extraction catalogs predate selection flags. Only add defaults from the current registry.
    defaults = feature_catalog(SACConfig(pixel_size=1.0 if unit_system == "um" else None))
    catalog = {name: {**defaults.get(name, {}), **metadata[name]} for name in raw if name in metadata}
    if missing := set(raw) - set(catalog):
        raise ValueError(f"Missing metadata for exported features: {', '.join(sorted(missing))}")
    return raw.loc[selected], ids.loc[selected], flags.loc[selected], catalog, run


def _settings(config):
    options = config or {}
    if set(options) - {"selection", "custom_features", "preprocessing", "graph", "unit_system"}:
        raise ValueError("Unknown phenotype option")
    preprocessing = PreprocessingConfig(**options.get("preprocessing", {}))
    graph = GraphConfig(**options.get("graph", {}))
    return preprocessing, graph


def preview_features(feature_run, config=None):
    options = config or {}
    preprocessing, _ = _settings(options)
    raw, _, flags, catalog, run = load_phenotype_inputs(feature_run, options.get("unit_system"))
    names = select_features(catalog, options.get("selection", "all"), options.get("custom_features", ()))
    prepared = prepare_features(raw, catalog, names, preprocessing, flags=flags,
                                lumen_enabled=run["feature_config"].get("apparent_lumen", True))
    return names, prepared.names


def _plot_umap(path, embedding, labels):
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    colors = colormaps["tab20"]
    for i, label in enumerate(np.unique(labels)):
        group = embedding[labels == label]
        axis.scatter(group[:, 0], group[:, 1], label=str(label), s=8, alpha=0.72, color=colors(i % 20))
    axis.set(xlabel="UMAP 1", ylabel="UMAP 2", title="SAC phenotype clusters")
    if len(np.unique(labels)) <= 25:
        axis.legend(title="Cluster", fontsize=7, frameon=False, ncols=2 if labels.max() > 12 else 1)
    figure.savefig(path, dpi=135)


def run_phenotype(feature_run, config=None, output_dir="output/phenotype", *, progress=lambda _: None):
    options = config or {}
    preprocessing, graph = _settings(options)
    path, _, artifacts = _source(feature_run)
    settings = {"selection": options.get("selection", "all"), "custom_features": options.get("custom_features", ()),
                "preprocessing": asdict(preprocessing), "graph": asdict(graph), "unit_system": options.get("unit_system")}
    hashes = {key: file_sha256(value) for key, value in {"run": path, **artifacts}.items()}
    dependencies = {name: version(name) for name in (
        "numpy", "pandas", "scipy", "scikit-learn", "igraph", "leidenalg", "umap-learn", "pynndescent",
    )}
    cache_key = hashlib.sha256(json.dumps(
        [_CACHE_VERSION, hashes, settings, dependencies], sort_keys=True,
    ).encode()).hexdigest()
    output = Path(output_dir).resolve()
    manifest = output / "phenotype.json"
    if output.exists():
        if manifest.is_file():
            saved = read_json(manifest)
            if (saved.get("cache_key") == cache_key and saved.get("artifacts")
                    and all((output / name).is_file() for name in saved["artifacts"])):
                progress("Cache hit")
                return {**saved, "cache_hit": True, "analysis_path": str(manifest)}
        raise FileExistsError(f"Output contains another or incomplete analysis; choose a new directory: {output}")
    progress("Load features and run QC")
    raw, ids, flags, catalog, run = load_phenotype_inputs(feature_run, settings["unit_system"])
    names = select_features(catalog, settings["selection"], settings["custom_features"])
    prepared = prepare_features(raw, catalog, names, preprocessing, flags=flags,
                                lumen_enabled=run["feature_config"].get("apparent_lumen", True))
    coords, labels, embedding, effective = cluster_phenotypes(prepared.matrix, graph, progress=progress)
    uid = raw.index[prepared.included_rows]
    progress("Save results")
    with artifact_directory(output) as stage:
        prepared.qc.to_csv(stage / "feature_qc.csv")
        prepared.events.to_csv(stage / "measurement_qc.csv", index=False)
        prepared.correlation.to_csv(stage / "spearman.csv")
        pd.DataFrame(coords, index=uid, columns=[f"PC{i + 1}" for i in range(coords.shape[1])]).to_csv(stage / "pca.csv")
        pd.DataFrame({"UMAP1": embedding[:, 0], "UMAP2": embedding[:, 1]}, index=uid).to_csv(stage / "umap.csv")
        clusters = ids.loc[uid, ["image_id"]].copy()
        clusters["cluster"] = labels
        clusters.to_csv(stage / "clusters.csv")
        pd.DataFrame({"instance_uid": raw.index, "included": prepared.included_rows}).to_csv(
            stage / "instance_qc.csv", index=False,
        )
        write_json(stage / "effective_features.json", {name: catalog[name] for name in prepared.names})
        _plot_umap(stage / "umap_clusters.png", embedding, labels)
        report = {
            "schema_version": "1.0", "cache_key": cache_key, "source_hashes": hashes, "parameters": settings,
            "dependency_versions": dependencies,
            "unit_system": ids["unit_system"].iloc[0], "effective_parameters": effective,
            "n_input_instances": len(raw), "n_clustered_instances": len(uid), "n_clusters": int(len(np.unique(labels))),
            "selected_features": names, "effective_features": prepared.names, "redundant_features": prepared.redundant,
            "median_imputed_cells": prepared.imputed, "log1p_features": prepared.transformations,
            "artifacts": sorted(p.name for p in stage.iterdir()),
        }
        write_json(stage / "phenotype.json", report)
    return {**report, "cache_hit": False, "analysis_path": str(manifest)}
