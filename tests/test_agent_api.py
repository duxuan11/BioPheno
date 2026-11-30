import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from biopheno.analyze import analyze_features
from biopheno.extract import extract_features
from biopheno.manifest import validate_manifest, write_json


@pytest.fixture
def manifest(tmp_path):
    images, wells = [], []
    y, x = np.indices((65, 65)) - 32
    for i, radius in enumerate((11, 13, 16, 18, 21)):
        image_id = f"sample-{i}"
        image_path, mask_path = f"img{i}.tif", f"mask{i}.tif"
        mask = (y*y + x*x <= radius**2).astype(np.uint32) * np.uint32(3_000_000_000)
        tifffile.imwrite(tmp_path / image_path, np.where(mask > 0, 50 + i * 20, 230).astype(np.uint8))
        tifffile.imwrite(tmp_path / mask_path, mask)
        images.append(dict(image_id=image_id, image_path=image_path, mask_path=mask_path,
                           mask_kind="instance_labels", plate_id="P1", well_id=f"A{i}", time_hours=72))
        wells.append(dict(
            plate_id="P1", well_id=f"A{i}", treatment_status="confirmed", role="untreated" if i == 0 else "treated",
            treatments=[] if i == 0 else [dict(compound="test", dose=1, unit="µM")],
            replicate_kind="biological", replicate_id="control" if i == 0 else f"rep{(i-1)//2}",
            expected_replicates=None if i == 0 else 2,
        ))
    path = tmp_path / "experiment.json"
    document = dict(schema_version="1.0", experiment_id="experiment", images=images, wells=wells)
    write_json(path, document)
    return path, document


def test_full_agent_flow_and_per_replicate_comparison(manifest, tmp_path):
    path, document = manifest
    validation = validate_manifest(path)
    assert validation["valid"] and validation["tasks"]["drug_comparison_inputs_present"]
    run = extract_features(path, output_dir=tmp_path/"features", preview_limit=1, workers=2)
    assert run["n_instances"] == 5
    metadata = pd.read_csv(tmp_path/"features"/"instances.csv")
    assert (metadata["mask_label"] == 3_000_000_000).all()
    assert len(list((tmp_path/"features"/"debug").glob("*.png"))) == 5
    result = analyze_features(
        run["run_path"], path, {"methods": ["drug", "pca", "cluster"], "control_role": "untreated"},
        tmp_path/"analysis",
    )
    assert result["drug"]["status"] == "ok"
    assert result["exploratory"]["px"]["cluster_k"] >= 2
    contrasts = pd.read_csv(tmp_path/"analysis"/"treatment_contrasts.csv")
    area = contrasts[contrasts["feature"] == "S.size.area"].iloc[0]
    assert area.n_replicates == area.expected_replicates == 2
    assert area.median_difference > 0
    assert pd.read_csv(tmp_path/"analysis"/"pca.csv").shape == (5, 5)

    # Correcting only experimental annotations is supported without reopening images.
    document["wells"] = []
    revised = tmp_path/"revised.json"
    write_json(revised, document)
    result = analyze_features(run["run_path"], revised, {"methods": ["drug"]}, tmp_path/"reanalysis")
    assert result["drug"]["n_images_unresolved"] == 5
    assert result["drug"]["status"] == "no_eligible_comparisons"

    document["images"][0]["pixel_size_um"] = 0.75
    write_json(revised, document)
    with pytest.raises(ValueError, match="Measurement inputs changed"):
        analyze_features(run["run_path"], revised, {"methods": ["drug"]}, tmp_path/"stale")


def test_manifest_local_partial_errors_and_mixed_units(manifest, tmp_path):
    path, document = manifest
    document["images"][0]["mask_path"] = "missing.tif"
    document["images"][1]["pixel_size_um"] = 0.5
    write_json(path, document)
    validation = validate_manifest(path)
    assert not validation["valid"]
    assert any(issue["code"] == "MASK_NOT_FOUND" for issue in validation["issues"])
    with pytest.raises(ValueError, match="MASK_NOT_FOUND"):
        extract_features(path, output_dir=tmp_path/"failed")
    assert not (tmp_path/"failed").exists()
    report = extract_features(path, output_dir=tmp_path/"partial", allow_partial=True)
    assert report["status"] == "partial" and report["n_instances"] == 4
    metadata = pd.read_csv(tmp_path/"partial"/"instances.csv")
    assert set(metadata["unit_system"]) == {"um", "px"}
    catalog = json.loads((tmp_path/"partial"/"feature_catalog.json").read_text(encoding="utf-8"))
    assert catalog["um"]["S.size.area"]["unit"] == "µm²"
    result = analyze_features(report["run_path"], path, {"methods": ["drug", "pca"], "control_role": "untreated"},
                              tmp_path/"partial-analysis")
    assert result["drug"]["status"] == "no_eligible_comparisons"
    assert result["extraction_status"] == "partial"


def test_conflict_and_duplicate_mapping(manifest):
    path, document = manifest
    document["wells"][0]["treatment_status"] = "conflict"
    document["images"][1]["mask_path"] = document["images"][0]["mask_path"]
    write_json(path, document)
    validation = validate_manifest(path)
    assert {"WELL_MAPPING_CONFLICT", "DUPLICATE_MASK_PATH"} <= {i["code"] for i in validation["issues"]}


def test_controls_require_matching_acquisition_and_known_time(manifest, tmp_path):
    path, document = manifest
    document["images"][0]["acquisition_group"] = "20x"
    for row in document["images"][1:]:
        row["acquisition_group"] = "10x"
    write_json(path, document)
    run = extract_features(path, output_dir=tmp_path / "features")
    options = {"methods": ["drug"], "control_role": "untreated"}
    report = analyze_features(run["run_path"], path, options, tmp_path / "acquisition")
    assert report["drug"]["n_unmatched_well_feature_rows"] > 0
    for row in document["images"]:
        row.update(acquisition_group="10x", time_hours=None)
    write_json(path, document)
    report = analyze_features(run["run_path"], path, options, tmp_path / "no-time")
    assert report["drug"]["n_well_feature_rows_missing_time"] > 0
    assert report["drug"]["n_treatment_feature_contrasts"] == 0
    report = analyze_features(
        run["run_path"], path, {**options, "allow_unknown_time": True}, tmp_path / "known-single-endpoint",
    )
    assert report["drug"]["n_treatment_feature_contrasts"] > 0


def test_discover_does_not_infer_physical_well(fake_flat_dataset):
    from biopheno.manifest import discover_manifest

    root = fake_flat_dataset["images"].parent
    result = discover_manifest(fake_flat_dataset["images"], fake_flat_dataset["masks"],
                               root / "discovered.json", experiment_id="legacy")
    assert result["images"] == 2
    document = json.loads((root / "discovered.json").read_text(encoding="utf-8"))
    assert document["wells"] == [] and "well_id" not in document["images"][0]
    assert [row["time_hours"] for row in document["images"]] == [0, 72]
