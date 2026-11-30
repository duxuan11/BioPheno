"""Explicit experiment input and machine-readable validation."""

import json
import math
from pathlib import Path


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, document):
    Path(path).write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve_input(root, value):
    if not isinstance(value, str) or not value.strip() or Path(value).anchor:
        raise ValueError("expected a relative path")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path escapes the manifest directory")
    return path


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_document(document, root, *, check_files=True):
    """Return issues and task availability without inferring missing associations."""
    issues = []

    def issue(code, location, message, *, severity="error", image_id=None):
        issues.append(dict(code=code, location=location, message=message, severity=severity, image_id=image_id))

    if not isinstance(document, dict):
        document = {}
    if document.get("schema_version") != "1.0":
        issue("UNSUPPORTED_SCHEMA", "schema_version", "Expected schema version 1.0")
    if not _text(document.get("experiment_id")):
        issue("INVALID_EXPERIMENT_ID", "experiment_id", "Expected a nonempty experiment ID")

    wells = document.get("wells", [])
    well_map = {}
    if not isinstance(wells, list):
        issue("INVALID_WELLS", "wells", "Expected a list")
        wells = []
    for index, row in enumerate(wells):
        loc = f"wells[{index}]"
        if not isinstance(row, dict) or not all(_text(row.get(k)) for k in ("plate_id", "well_id")):
            issue("INVALID_WELL_KEY", loc, "Expected plate_id and well_id")
            continue
        key = row["plate_id"], row["well_id"]
        if key in well_map:
            issue("DUPLICATE_WELL", loc, "Duplicate plate_id and well_id")
            continue
        well_map[key] = row
        status = row.get("treatment_status", "unknown")
        if status not in ("confirmed", "unknown", "conflict"):
            issue("INVALID_TREATMENT_STATUS", loc, "Expected confirmed, unknown or conflict")
            continue
        if status == "conflict":
            issue("WELL_MAPPING_CONFLICT", loc, "Treatment evidence conflicts", severity="warning")
        if status != "confirmed":
            continue
        role = row.get("role")
        treatments = row.get("treatments")
        if role not in ("treated", "vehicle", "untreated") or not isinstance(treatments, list):
            issue("INVALID_TREATMENT", loc, "Confirmed wells require a role and a treatments list")
        elif role == "treated" and not treatments or role == "untreated" and treatments:
            issue("INVALID_TREATMENT", loc, "Treated wells need a treatment and untreated wells need an empty list")
        elif any(
            not isinstance(t, dict) or not _text(t.get("compound")) or not _number(t.get("dose"))
            or t["dose"] < 0 or not _text(t.get("unit")) for t in treatments
        ):
            issue("INVALID_TREATMENT", loc, "Each treatment needs a compound, nonnegative dose and unit")
        if row.get("replicate_kind") not in (None, "biological", "technical"):
            issue("INVALID_REPLICATE", loc, "replicate_kind must be biological, technical or null")
        if row.get("replicate_id") is not None and not _text(row["replicate_id"]):
            issue("INVALID_REPLICATE", loc, "replicate_id must be a nonempty string or null")
        expected = row.get("expected_replicates")
        if expected is not None and (type(expected) is not int or expected < 1):
            issue("INVALID_REPLICATE", loc, "expected_replicates must be a positive integer or null")

    images = document.get("images")
    ids = set()
    used_paths = {"image_path": set(), "mask_path": set()}
    mapped, ready = 0, 0
    treated_blocks, control_blocks = set(), set()
    if not isinstance(images, list) or not images:
        issue("INVALID_IMAGES", "images", "Expected a nonempty list")
        images = []
    for index, row in enumerate(images):
        loc = f"images[{index}]"
        if not isinstance(row, dict) or not _text(row.get("image_id")):
            issue("INVALID_IMAGE_ID", loc, "Expected a nonempty image ID")
            continue
        image_id = row["image_id"]
        if image_id in ids:
            issue("DUPLICATE_IMAGE_ID", loc, "Duplicate image ID")
            continue
        ids.add(image_id)
        for field in ("image_path", "mask_path"):
            try:
                path = resolve_input(root, row.get(field))
            except (ValueError, OSError) as exc:
                issue("INVALID_INPUT_PATH", f"{loc}.{field}", str(exc), image_id=image_id)
                continue
            if check_files and not path.is_file():
                issue("IMAGE_NOT_FOUND" if field == "image_path" else "MASK_NOT_FOUND",
                      f"{loc}.{field}", str(row.get(field)), image_id=image_id)
            if path in used_paths[field]:
                issue(f"DUPLICATE_{field.upper()}", loc, f"{field} is already assigned to another image")
            used_paths[field].add(path)
        if row.get("mask_kind") not in ("instance_labels", "binary"):
            issue("INVALID_MASK_KIND", loc, "Expected instance_labels or binary", image_id=image_id)
        for field in ("pixel_size_um", "time_hours"):
            value = row.get(field)
            if value is not None and (not _number(value) or (field == "pixel_size_um" and value <= 0)):
                issue("INVALID_IMAGE_METADATA", f"{loc}.{field}", "Invalid numeric value", image_id=image_id)
        offset = row.get("mask_offset")
        if offset is not None and (not isinstance(offset, list) or len(offset) != 2
                                   or any(type(v) is not int for v in offset)):
            issue("INVALID_MASK_OFFSET", loc, "Expected [dy, dx] in integer pixels", image_id=image_id)
        key = row.get("plate_id"), row.get("well_id")
        if any(value is not None and not _text(value) for value in key):
            issue("INVALID_WELL_REFERENCE", loc, "Expected string or null identifiers")
            continue
        for field in ("field_id", "acquisition_group"):
            if row.get(field) is not None and not _text(row[field]):
                issue("INVALID_IMAGE_METADATA", f"{loc}.{field}", "Expected a nonempty string or null")
        well = well_map.get(key)
        if well and well.get("treatment_status") == "confirmed":
            mapped += 1
            if well.get("replicate_id") and well.get("replicate_kind") in ("technical", "biological"):
                ready += 1
                acquisition = row.get("acquisition_group")
                if _number(row.get("time_hours")) and (acquisition is None or _text(acquisition)):
                    block = (key[0], row["time_hours"], row.get("pixel_size_um") is not None,
                             acquisition, well["replicate_kind"])
                    if well.get("role") == "treated":
                        treated_blocks.add(block)
                    elif well.get("role") in ("vehicle", "untreated"):
                        control_blocks.add(block)
            else:
                issue("REPLICATE_METADATA_MISSING", loc, "Replicate ID or type is unknown",
                      severity="warning", image_id=image_id)
        else:
            issue("TREATMENT_UNRESOLVED", loc, "Image has no confirmed treatment mapping",
                  severity="warning", image_id=image_id)
    errors = [entry for entry in issues if entry["severity"] == "error"]
    return {
        "schema_version": "1.0", "valid": not errors, "images": len(images),
        "images_with_confirmed_treatment": mapped, "images_with_confirmed_replicate": ready,
        "tasks": {"extract": not errors, "drug_summary": not errors and mapped > 0,
                  "drug_comparison_inputs_present": not errors and bool(treated_blocks & control_blocks)},
        "issues": issues,
    }


def validate_manifest(manifest_path):
    path = Path(manifest_path).resolve()
    return validate_document(read_json(path), path.parent)


def discover_manifest(images_dir, masks_dir, manifest_path, *, experiment_id, mask_kind="instance_labels"):
    """Convert the existing day/FOV discovery convention into an editable manifest."""
    from biopheno.inputs import discover

    if not _text(experiment_id) or mask_kind not in ("instance_labels", "binary"):
        raise ValueError("Invalid experiment_id or mask_kind")
    manifest_path = Path(manifest_path).resolve()
    if manifest_path.exists():
        raise FileExistsError(f"Manifest already exists: {manifest_path}")
    dataset = discover(images_dir, masks_dir)
    rows = []
    for frame in dataset.frames:
        try:
            image = frame.image.resolve().relative_to(manifest_path.parent)
            mask = frame.mask.resolve().relative_to(manifest_path.parent)
        except ValueError as exc:
            raise ValueError("Write the manifest in a common ancestor of the image and mask directories") from exc
        rows.append({
            "image_id": frame.image.stem, "image_path": image.as_posix(), "mask_path": mask.as_posix(),
            "mask_kind": mask_kind, "field_id": frame.fov, "time_hours": frame.day_number * 24,
        })
    document = {"schema_version": "1.0", "experiment_id": experiment_id, "images": rows, "wells": []}
    write_json(manifest_path, document)
    return {"manifest_path": str(manifest_path), "images": len(rows),
            "unmatched_masks": [path.name for path in dataset.unmatched_masks]}
