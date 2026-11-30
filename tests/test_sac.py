import numpy as np
import pytest

from biopheno.sac_preprocess import preprocess_sac
from biopheno.sac import SACConfig, extract_sac, feature_catalog


def _disk(radius=30, shape=(101, 101)):
    y, x = np.indices(shape) - np.array(shape)[:, None, None] // 2
    return y, x, y**2 + x**2 <= radius**2


def test_shape_geometry_and_calibration():
    y, x, disk = _disk()
    ellipse = y**2 / 15**2 + x**2 / 30**2 <= 1
    opts = SACConfig(modules=("S",), pixel_size=2)
    circle, _, _ = extract_sac(None, disk, opts)
    oval, _, _ = extract_sac(None, ellipse, opts)
    assert circle["S.size.area"] == disk.sum() * 4
    assert circle["S.size.max_feret_diameter"] == pytest.approx(120, rel=0.04)
    assert circle["S.geometry.circularity"] == pytest.approx(1, abs=0.04)
    assert circle["S.geometry.eccentricity"] == pytest.approx(0)
    assert circle["S.contour.curvature_mean"] == pytest.approx(1 / 60, rel=0.3)
    assert oval["S.geometry.aspect_ratio"] == pytest.approx(2, rel=0.04)
    assert oval["S.geometry.eccentricity"] > 0.8
    assert feature_catalog(opts)["S.size.area"]["unit"] == "µm²"


def test_appearance_mask_background_and_texture():
    y, x, mask = _disk()
    flat = np.full(mask.shape, 0.4)
    patterned = np.where((x // 3 + y // 3) % 2 == 0, 0.3, 0.7)
    opts = SACConfig(modules=("A",))
    a, _, _ = extract_sac(flat, mask, opts)
    b, _, _ = extract_sac(patterned, mask, opts)
    changed, _, _ = extract_sac(np.where(mask, patterned, np.nan), mask, opts)
    assert a["A.intensity.mean"] < b["A.intensity.mean"]
    assert a["A.texture.glcm_contrast"] == 0 < b["A.texture.glcm_contrast"]
    assert b["A.heterogeneity.local_entropy_mean"] > a["A.heterogeneity.local_entropy_mean"]
    assert np.isnan(a["A.texture.glcm_correlation"])
    assert np.isnan(a["A.intensity.skewness"])
    np.testing.assert_array_equal(list(b.values()), list(changed.values()))


def test_configuration_reuses_bright_and_dark_particles():
    y, x, mask = _disk(radius=43)

    def image_at(position):
        bright = 0.35 * np.exp(-((x - position)**2 + (y - 5)**2) / 8)
        dark = 0.30 * np.exp(-((x - position)**2 + (y + 5)**2) / 8)
        return 0.5 + bright - dark

    center, _, debug = extract_sac(image_at(2), mask, debug=True)
    rim, _, _ = extract_sac(image_at(35), mask)
    only_c, _, _ = extract_sac(image_at(2), mask, SACConfig(modules=("C",)))
    assert center["A.granularity.particle_count"] == rim["A.granularity.particle_count"] == 2
    assert center["C.granular.core_fraction"] == 1
    assert rim["C.granular.rim_fraction"] == 1
    assert center["C.granular.mean_relative_depth"] > rim["C.granular.mean_relative_depth"]
    assert center["C.granular.mean_relative_depth"] == only_c["C.granular.mean_relative_depth"]
    assert center["C.granular.mean_nearest_neighbor"] == pytest.approx(10, abs=1)
    assert set(np.unique(debug["layers"])) == set(range(6))


def test_apparent_lumen_solid_disabled_and_border():
    y, x, mask = _disk(radius=40)
    cyst = np.where(y**2 + x**2 <= 13**2, 0.7, 0.35)
    solid, solid_qc, _ = extract_sac(np.full(mask.shape, 0.35), mask)
    measured, qc, debug = extract_sac(cyst, mask, debug=True)
    disabled, disabled_qc, _ = extract_sac(cyst, mask, SACConfig(apparent_lumen=False))
    cropped, cropped_qc, _ = extract_sac(cyst, mask, touches_border=True)
    assert solid_qc["apparent_lumen_valid"] and solid["C.luminal.apparent_count"] == 0
    assert qc["apparent_lumen_valid"] and measured["C.luminal.apparent_count"] == 1
    assert measured["C.luminal.apparent_area_ratio"] == pytest.approx(13**2 / 40**2, abs=0.02)
    assert measured["C.radial.core_rim_difference"] == pytest.approx(0.35)
    assert debug["apparent_lumen"].any()
    for result, flags in ((disabled, disabled_qc), (cropped, cropped_qc)):
        assert not flags["apparent_lumen_valid"]
        assert np.isnan(result["C.luminal.apparent_count"])


def test_missing_measurements_and_repeatability():
    y, x, mask = _disk()
    image = np.full(mask.shape, 0.5)
    for invalid in (np.zeros_like(mask), np.eye(3, dtype=bool), np.full((20, 20), 2)):
        values, qc, _ = extract_sac(image, invalid)
        assert not qc["mask_valid"] and np.isnan(list(values.values())).all()
    values, qc, _ = extract_sac(image[:-1], mask)
    assert qc["mask_valid"] and not qc["roi_valid"]
    assert np.isfinite(values["S.size.area"]) and np.isnan(values["A.intensity.mean"])
    first, qc, _ = extract_sac(image, mask)
    second, _, _ = extract_sac(image, mask)
    assert qc["particles_valid"] and first["A.granularity.particle_count"] == 0
    assert np.isnan(first["C.granular.mean_relative_depth"])
    assert np.isnan(first["A.granularity.mean_scale"])
    assert list(first) == list(second) == list(feature_catalog())
    np.testing.assert_array_equal(list(first.values()), list(second.values()))
    tiny_scale, qc, _ = extract_sac(image, mask, SACConfig(pixel_size=10))
    assert not qc["particles_valid"] and np.isnan(tiny_scale["A.granularity.particle_count"])


def test_sac_analysis_imputation_preserves_input():
    raw = np.array([[0.1, np.nan, 3], [0.4, 0.4, 2], [np.nan, np.nan, 1]])
    original = raw.copy()
    names = ["C.radial.slope", "C.granular.mean_relative_depth", "S.size.area"]
    matrix, kept, qc = preprocess_sac(raw, names, ("C",), 0.5)
    assert kept == ["C.radial.slope"]
    assert qc["median_imputed_cells_by_feature"] == {"C.radial.slope": 1}
    assert qc["n_rows_without_selected_measurements"] == 1
    assert np.isfinite(matrix).all()
    np.testing.assert_array_equal(raw, original)
