"""Orchestrate analysis of a saved extraction run."""

from pathlib import Path

import pandas as pd

from biopheno import __version__
from biopheno.extract import artifact_directory, file_sha256, image_inputs
from biopheno.manifest import read_json, resolve_input, validate_document, write_json
from .drug_response import summarize_drug_response
from .exploration import explore


def analyze_features(feature_run, manifest_path, analysis_config=None, output_dir="output/biopheno-analysis"):
    """Analyze a feature run against the original measurements and optionally corrected experimental annotations."""
    provided = analysis_config or {}
    config = {
        "methods": ("pca", "umap", "cluster", "drug"), "modules": ("S", "A", "C"), "min_coverage": 0.5,
        "seed": 0, "umap_neighbors": 15, "clusters": None, "control_role": "vehicle",
        "allow_unknown_time": False, **provided,
    }
    if set(provided) - {"methods", "modules", "min_coverage", "seed", "umap_neighbors", "clusters",
                        "control_role", "allow_unknown_time"}:
        raise ValueError("Unknown analysis option")
    if not config["methods"] or set(config["methods"]) - {"pca", "umap", "cluster", "drug"}:
        raise ValueError("Invalid analysis methods")
    if not config["modules"] or set(config["modules"]) - {"S", "A", "C"} or not 0 < config["min_coverage"] <= 1:
        raise ValueError("Invalid modules or min_coverage")
    if config["control_role"] not in ("vehicle", "untreated"):
        raise ValueError("Invalid control role")
    if type(config["allow_unknown_time"]) is not bool:
        raise ValueError("allow_unknown_time must be a boolean")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    if type(config["umap_neighbors"]) is not int or config["umap_neighbors"] < 2:
        raise ValueError("umap_neighbors must be an integer >=2")
    if config["clusters"] is not None and (type(config["clusters"]) is not int or not 2 <= config["clusters"] <= 11):
        raise ValueError("clusters must be an integer from 2 to 11")
    feature_run = Path(feature_run).resolve()
    if feature_run.is_dir():
        feature_run = feature_run / "run.json"
    run = read_json(feature_run)
    manifest_path = Path(manifest_path).resolve()
    document = read_json(manifest_path)
    validation = validate_document(document, manifest_path.parent, check_files=False)
    if not validation["valid"]:
        errors = [issue for issue in validation["issues"] if issue["severity"] == "error"]
        skipped = {row["image_id"] for row in run["images"] if row["status"] == "skipped"}
        if any(issue["image_id"] not in skipped for issue in errors):
            raise ValueError(f"Invalid analysis manifest: {errors}")
    found = {row["image_id"]: image_inputs(row) for row in run["images"]}
    provided_inputs = {row["image_id"]: image_inputs(row) for row in document["images"]}
    if (run["schema_version"] != "1.0" or run["experiment_id"] != document["experiment_id"]
            or Path(run["input_root"]) != manifest_path.parent or found != provided_inputs):
        raise ValueError("Measurement inputs changed. Extract features for this manifest first")
    root = feature_run.parent
    ids = pd.read_csv(resolve_input(root, run["artifacts"]["instances"]),
                      dtype={"image_id": str, "instance_uid": str}, keep_default_na=False)
    features = pd.read_csv(resolve_input(root, run["artifacts"]["features"]), dtype={"instance_uid": str})
    data = ids.merge(features, on="instance_uid", validate="one_to_one")
    if len(data) != len(ids) or len(data) != len(features) or len(data) != run["n_instances"]:
        raise ValueError("Instance metadata and features have different row identities")
    groups = {row["image_id"]: row.get("acquisition_group") for row in document["images"]}
    data["acquisition_group"] = data["image_id"].map(groups)
    names = [name for name in features.columns if name[0] in config["modules"] and name[1:2] == "."]
    if not names:
        raise ValueError("No exported features match the selected SAC modules")
    report = {
        "schema_version": "1.0", "engine_version": __version__, "experiment_id": run["experiment_id"],
        "feature_run": str(feature_run), "manifest": str(manifest_path), "analysis_config": config,
        "manifest_sha256": file_sha256(manifest_path), "feature_run_sha256": file_sha256(feature_run),
        "extraction_status": run["status"], "n_instances": len(data),
    }
    with artifact_directory(output_dir) as out:
        report["exploratory"] = explore(data, names, out, config)
        if "drug" in config["methods"]:
            report["drug"] = summarize_drug_response(
                data, document["images"], document.get("wells", []), names, out, config["control_role"],
                config["allow_unknown_time"],
            )
        write_json(out / "validation.json", validation)
        report["artifacts"] = sorted(path.name for path in out.iterdir())
        write_json(out / "analysis.json", report)
    return {**report, "analysis_path": str(Path(output_dir).resolve() / "analysis.json")}
