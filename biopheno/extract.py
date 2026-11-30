"""Extract reproducible SAC artifacts from a validated experiment manifest."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import io
import tifffile

from biopheno import __version__
from biopheno.diagnostics import save_debug
from biopheno.imaging import _place
from biopheno.manifest import read_json, resolve_input, validate_document, write_json
from biopheno.sac import SACConfig, extract_sac, feature_catalog

_INPUT_FIELDS = ("image_id", "image_path", "mask_path", "mask_kind", "pixel_size_um", "mask_offset")
_INSTANCE_FIELDS = ("instance_uid", "image_id", "mask_label", "unit_system")


def image_inputs(row):
    return {field: row.get(field) for field in _INPUT_FIELDS}


@contextmanager
def artifact_directory(output_dir):
    """Publish a complete run into a new directory, without overwriting an existing run."""
    target = Path(output_dir).resolve()
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".biopheno-") as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        yield staging
        staging.rename(target)


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_image(path):
    return tifffile.imread(path) if path.suffix.lower() in (".tif", ".tiff") else io.imread(path)


def _extract_image(root, experiment_id, row, config, preview_limit):
    image_path = resolve_input(root, row["image_path"])
    mask_path = resolve_input(root, row["mask_path"])
    image, mask = _read_image(image_path), _read_image(mask_path)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError("Expected a native 2D grayscale or RGB(A) image")
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "biu" or (mask < 0).any():
        raise ValueError("Mask must be a 2D nonnegative integer array")
    if row["mask_kind"] == "binary":
        if not np.isin(mask, (0, 1, 255)).all():
            raise ValueError("Binary mask pixels must be 0, 1 or 255")
        labels, _ = ndimage.label(mask != 0, structure=np.ones((3, 3), dtype=bool))
        label_ids = np.arange(labels.max() + 1)
    else:
        # Remap sparse IDs before find_objects to bound allocations by observed labels.
        label_ids, inverse = np.unique(mask, return_inverse=True)
        if label_ids[0] != 0:
            label_ids = np.r_[np.array([0], dtype=label_ids.dtype), label_ids]
            inverse += 1
        labels = inverse.reshape(mask.shape)
    offset = row.get("mask_offset")
    if offset is not None:
        labels = _place(labels, *offset, image.shape[:2])
        if len(label_ids) > 1 and not labels.any():
            raise ValueError("mask_offset moves all instances outside the image")
    elif labels.shape != image.shape[:2]:
        raise ValueError("Image and mask shapes differ. Supply a verified mask_offset")
    height, width = labels.shape
    metadata, values, validity, previews = [], [], [], []
    boxes = ndimage.find_objects(labels)
    ranks = sorted(
        (i for i, box in enumerate(boxes) if box is not None),
        key=lambda i: -np.prod([axis.stop - axis.start for axis in boxes[i]]),
    )[:preview_limit] if "C" in config.modules and preview_limit else []
    for index, box in enumerate(boxes):
        if box is None:
            continue
        label = int(label_ids[index + 1])
        uid_fields = (experiment_id, row["image_id"], label)
        uid = sha256(json.dumps(uid_fields, ensure_ascii=False).encode()).hexdigest()
        r, c = box
        local_mask = labels[box] == index + 1
        result, flags, debug = extract_sac(
            image[box], local_mask, config, debug=index in ranks,
            touches_border=r.start == 0 or c.start == 0 or r.stop == height or c.stop == width,
        )
        metadata.append({
            "instance_uid": uid, "image_id": row["image_id"], "mask_label": label,
            "unit_system": "um" if config.pixel_size is not None else "px",
            "pixel_size_um": config.pixel_size, "r0": r.start, "c0": c.start, "r1": r.stop, "c1": c.stop,
        })
        values.append({"instance_uid": uid, **result})
        validity.append({"instance_uid": uid, **flags, "valid_features": sum(np.isfinite(v) for v in result.values())})
        if debug and "layers" in debug:
            previews.append((uid, debug))
    provenance = {
        **image_inputs(row), "image_sha256": file_sha256(image_path), "mask_sha256": file_sha256(mask_path),
        "instances": len(metadata), "status": "ok",
    }
    return metadata, values, validity, previews, provenance


def extract_features(manifest_path, feature_config=None, output_dir="output/biopheno-features",
                     *, allow_partial=False, preview_limit=0, workers=1):
    """Export per-instance features and QC. Mixed calibrations retain an explicit unit system per row."""
    if type(workers) is not int or workers < 1 or type(preview_limit) is not int or preview_limit < 0:
        raise ValueError("workers must be positive and preview_limit must be nonnegative")
    manifest_path = Path(manifest_path).resolve()
    document = read_json(manifest_path)
    validation = validate_document(document, manifest_path.parent)
    errors = [issue for issue in validation["issues"] if issue["severity"] == "error"]
    if errors and (not allow_partial or any(issue["image_id"] is None for issue in errors)):
        raise ValueError(f"Manifest validation failed: {[(i['code'], i['location']) for i in errors]}")
    skip = {issue["image_id"] for issue in errors}
    config = feature_config if isinstance(feature_config, SACConfig) else SACConfig(**(feature_config or {}))
    if config.pixel_size is not None:
        raise ValueError("Put per-image pixel_size_um in the manifest")
    names = list(feature_catalog(config))
    run = {
        "schema_version": "1.0", "engine_version": __version__, "experiment_id": document["experiment_id"],
        "feature_config": asdict(config), "manifest_sha256": file_sha256(manifest_path),
        "input_root": str(manifest_path.parent),
        "allow_partial": allow_partial, "images": [],
        "artifacts": {
            "features": "all_features.csv", "instances": "instances.csv", "validity": "validity.csv",
            "catalog": "feature_catalog.json", "validation": "validation.json",
        },
    }

    def process(row):
        if row["image_id"] in skip:
            return [], [], [], [], {**image_inputs(row), "status": "skipped", "reason": "INVALID_IMAGE_INPUT"}
        try:
            calibrated = replace(config, pixel_size=row.get("pixel_size_um"))
            return _extract_image(manifest_path.parent, document["experiment_id"], row, calibrated, preview_limit)
        except (ValueError, OSError) as exc:
            if not allow_partial:
                raise ValueError(f"{row['image_id']}: {exc}") from exc
            return [], [], [], [], {**image_inputs(row), "status": "skipped", "reason": str(exc)}

    metadata, values, validity = [], [], []
    with artifact_directory(output_dir) as out, ThreadPoolExecutor(max_workers=workers) as executor:
        for ids, rows, flags, previews, provenance in executor.map(process, document["images"]):
            metadata.extend(ids)
            values.extend(rows)
            validity.extend(flags)
            run["images"].append(provenance)
            for uid, debug in previews:
                save_debug(out / "debug" / f"{uid}.png", debug)
        if not any(row["status"] == "ok" for row in run["images"]):
            raise ValueError("No image could be processed")
        run["status"] = "partial" if any(row["status"] == "skipped" for row in run["images"]) else "ok"
        run["n_instances"] = len(metadata)
        if (out / "debug").exists():
            run["artifacts"]["debug"] = "debug"
        pd.DataFrame(values, columns=("instance_uid", *names)).to_csv(out / "all_features.csv", index=False)
        pd.DataFrame(metadata, columns=(*_INSTANCE_FIELDS, "pixel_size_um", "r0", "c0", "r1", "c1")).to_csv(
            out / "instances.csv", index=False,
        )
        qc_columns = ("instance_uid", "mask_valid", "roi_valid", "touches_border", "fragmented",
                      "low_gradient", "particles_valid", "apparent_lumen_valid", "valid_features")
        pd.DataFrame(validity, columns=qc_columns).to_csv(out / "validity.csv", index=False)
        write_json(out / "feature_catalog.json", {
            "px": feature_catalog(config), "um": feature_catalog(replace(config, pixel_size=1.0)),
        })
        write_json(out / "validation.json", validation)
        write_json(out / "run.json", run)
    return {**run, "run_path": str(Path(output_dir).resolve() / "run.json")}
