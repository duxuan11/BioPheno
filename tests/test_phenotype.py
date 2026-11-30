import json

import numpy as np
import pandas as pd
import pytest

from biopheno.analysis.feature_preprocessing import PreprocessingConfig, prepare_features
from biopheno.analysis.feature_selection import select_features
from biopheno.analysis.phenotype import run_phenotype
from biopheno.analysis.phenotype_clustering import GraphConfig, cluster_phenotypes
from biopheno.sac import feature_catalog


def test_metadata_and_all_selection_modes():
    catalog = feature_catalog()
    all_features = select_features(catalog)
    size = select_features(catalog, "size_only")
    size_free = select_features(catalog, "exclude_absolute_size")
    assert set(size) | set(size_free) == set(all_features)
    assert set(size).isdisjoint(size_free)
    assert "S.size.area" in size
    assert "S.geometry.aspect_ratio" in size_free
    assert catalog["C.luminal.apparent_count"]["conditional"]
    for category, mode in zip("SAC", ("shape", "appearance", "configuration"), strict=True):
        assert all(catalog[name]["category"] == category for name in select_features(catalog, mode))
    assert select_features(catalog, "custom", all_features[:2][::-1]) == all_features[:2]
    with pytest.raises(ValueError, match="Unknown features"):
        select_features(catalog, "custom", ["not.available"])


def test_qc_transform_redundancy_and_balancing_preserve_raw():
    index = pd.Index([f"i{i}" for i in range(9)], name="instance_uid")
    raw = pd.DataFrame({
        "S.size.area": [1, 2, 3, 4, 5, 6, 7, 8, 300],
        "S.size.major_axis": [2, 4, 6, 8, 10, 12, 14, 16, 600],
        "S.geometry.solidity": [.8, .4, .7, .8, .5, .5, .9, .8, .6],
        "A.intensity.mean": [.5, .5, .5, .5, .5, .5, np.inf, .5, .5],
        "A.contrast.p90_p10": [.01, .02, .05, .15, .03, .01, .07, .13, .09],
        "A.granularity.particle_count": [0, 2, 4, 3, 2, 3, 5, 1, 4],
        "C.granular.mean_nearest_neighbor": [np.nan, np.nan, 1, 2, 2, 1, 3, np.nan, 4],
        "C.luminal.apparent_count": [np.nan] * 9,
    }, index=index)
    original = raw.copy()
    flags = pd.DataFrame({"particles_valid": [True, False, True, True, True, True, True, True, True]}, index=index)
    selected = list(raw)
    config = PreprocessingConfig(balance_sac=True)
    result = prepare_features(raw, feature_catalog(), selected, config, flags=flags, lumen_enabled=False)
    pd.testing.assert_frame_equal(raw, original)
    assert result.redundant["S.size.major_axis"]["retained_feature"] == "S.size.area"
    assert result.qc.loc["A.intensity.mean", "decision"] == "low_variance"
    assert result.qc.loc["A.intensity.mean", "inf"] == 1
    events = set(map(tuple, result.events.to_numpy()))
    assert ("i8", "S.size.area", "outlier") in events
    assert ("i0", "C.granular.mean_nearest_neighbor", "structure_absent") in events
    assert ("i1", "C.granular.mean_nearest_neighbor", "calculation_unavailable") in events
    assert ("i7", "C.granular.mean_nearest_neighbor", "not_applicable") in events
    assert ("i2", "C.luminal.apparent_count", "not_applicable") in events
    assert "S.size.area" in result.transformations and result.included_rows.all()
    for category in {name[0] for name in result.names}:
        cols = [i for i, name in enumerate(result.names) if name[0] == category]
        assert result.matrix[:, cols].var(axis=0).sum() == pytest.approx(1)
    robust = prepare_features(raw, feature_catalog(), ["S.size.area"], PreprocessingConfig(scaling="robust"))
    assert np.median(robust.matrix[:, 0]) == pytest.approx(0)


def test_graph_is_seeded_and_bounds_dimensions():
    rng = np.random.default_rng(42)
    data = np.vstack([rng.normal(offset, .08, (12, 3)) for offset in (-3, 0, 3)])
    config = GraphConfig(pca_components=20, knn_neighbors=5)
    one = cluster_phenotypes(data, config)
    two = cluster_phenotypes(data, config)
    for before, after in zip(one[:3], two[:3], strict=True):
        np.testing.assert_array_equal(before, after)
    assert one[3]["pca_components"] == 3
    assert one[3]["knn_neighbors"] == 5
    assert one[3]["undirected_graph_edges"] <= 5 * len(data)
    assert len(set(one[1])) >= 3
    tiny = cluster_phenotypes(np.array([[0., 0], [1, 4], [2, 1]]))
    assert tiny[3]["pca_components"] == 2
    assert tiny[3]["knn_neighbors"] == 1


def test_artifact_export_and_cache(tmp_path):
    source = tmp_path / "features"
    source.mkdir()
    names = ["S.size.area", "A.intensity.mean"]
    uids = [f"uid{i}" for i in range(8)]
    pd.DataFrame({"instance_uid": uids, names[0]: np.arange(8) + 1, names[1]: np.arange(8) % 3}).to_csv(
        source / "features.csv", index=False,
    )
    pd.DataFrame({"instance_uid": uids, "image_id": ["early", "late"] * 4, "unit_system": "px"}).to_csv(
        source / "ids.csv", index=False,
    )
    pd.DataFrame({"instance_uid": uids, "mask_valid": True, "roi_valid": True}).to_csv(
        source / "flags.csv", index=False,
    )
    # Exercise the metadata upgrade for already saved feature runs.
    old_fields = ("category", "submodule", "unit", "description")
    full_catalog = feature_catalog()
    (source / "catalog.json").write_text(json.dumps({"px": {
        name: {key: full_catalog[name][key] for key in old_fields} for name in names
    }}))
    (source / "run.json").write_text(json.dumps({
        "n_instances": 8, "feature_config": {}, "artifacts": {
            "features": "features.csv", "instances": "ids.csv", "validity": "flags.csv", "catalog": "catalog.json",
        },
    }))
    opts = {"graph": {"knn_neighbors": 3}}
    output = tmp_path / "result"
    progress = []
    report = run_phenotype(source, opts, output, progress=progress.append)
    assert not report["cache_hit"] and report["n_clustered_instances"] == 8
    assert report["log1p_features"] == [names[0]]
    assert {"PCA", "KNN graph", "Leiden", "UMAP", "Save results"}.issubset(progress)
    assert (output / "umap_clusters.png").stat().st_size > 0
    assert pd.read_csv(output / "clusters.csv")["instance_uid"].to_list() == uids
    assert run_phenotype(source, opts, output)["cache_hit"]
    with pytest.raises(FileExistsError):
        run_phenotype(source, {"graph": {"knn_neighbors": 4}}, output)
