"""Plate-matched descriptive drug comparisons."""

import json

import numpy as np
import pandas as pd


_WELL_KEYS = ["plate_id", "well_id", "time_hours", "unit_system", "acquisition_group", "feature"]
_BLOCK = ["plate_id", "time_hours", "unit_system", "acquisition_group", "feature", "replicate_kind"]


def _condition(well):
    if not well or well.get("treatment_status") != "confirmed":
        return None
    treatments = [{"compound": t["compound"], "dose": float(t["dose"]), "unit": t["unit"]}
                  for t in well["treatments"]]
    return json.dumps(sorted(treatments, key=lambda t: (t["compound"], t["unit"], t["dose"])),
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def summarize_drug_response(data, images, wells, names, out, control_role, allow_unknown_time):
    """Aggregate wells before comparisons. A control must share plate, time, units and replicate type."""
    image_map = {row["image_id"]: row for row in images}
    well_map = {(row["plate_id"], row["well_id"]): row for row in wells}
    info = []
    for image in image_map.values():
        key = image.get("plate_id"), image.get("well_id")
        well = well_map.get(key, {})
        condition = _condition(well)
        info.append({
            "image_id": image["image_id"], "plate_id": key[0], "well_id": key[1],
            "time_hours": image.get("time_hours"), "treatment_status": well.get("treatment_status", "unknown"),
            "acquisition_group": image.get("acquisition_group"),
            "condition": condition, "role": well.get("role") if condition is not None else None,
            "replicate_id": well.get("replicate_id"), "replicate_kind": well.get("replicate_kind"),
            "expected_replicates": well.get("expected_replicates"),
        })
    annotations = pd.DataFrame(info)
    annotations.to_csv(out / "image_annotations.csv", index=False)
    joined = data.merge(annotations.drop(columns="acquisition_group"), on="image_id", how="left", validate="many_to_one")
    named = joined[joined["plate_id"].notna() & joined["well_id"].notna()]
    long = named.melt(id_vars=_WELL_KEYS[:-1],
                      value_vars=names, var_name="feature", value_name="value")
    summary = long.groupby(_WELL_KEYS, dropna=False, sort=False).agg(
        well_median=("value", "median"), n_measured=("value", "count"), n_instances=("value", "size"),
    ).reset_index()
    design = annotations[annotations["plate_id"].notna() & annotations["well_id"].notna()].drop_duplicates(
        ["plate_id", "well_id"],
    ).drop(columns=["time_hours", "image_id", "acquisition_group"])
    summary = summary.merge(design, on=["plate_id", "well_id"], how="left", validate="many_to_one")
    summary.to_csv(out / "well_features.csv", index=False)

    eligible = summary[summary["replicate_id"].notna() & summary["replicate_kind"].notna()
                       & summary["well_median"].notna()]
    n_time_excluded = 0
    if not allow_unknown_time:
        n_time_excluded = int(eligible["time_hours"].isna().sum())
        eligible = eligible[eligible["time_hours"].notna()]
    controls = eligible[eligible["role"] == control_role]
    by_control_replicate = controls.groupby([*_BLOCK, "replicate_id"], dropna=False, sort=False).agg(
        control_replicate_median=("well_median", "median"), n_control_wells=("well_median", "size"),
    ).reset_index()
    control_medians = by_control_replicate.groupby(_BLOCK, dropna=False, sort=False).agg(
        control_median=("control_replicate_median", "median"), n_control_wells=("n_control_wells", "sum"),
        n_control_replicates=("control_replicate_median", "size"),
    ).reset_index()
    control_kinds = controls.groupby(_BLOCK, dropna=False, sort=False).agg(
        control_conditions=("condition", "nunique"),
    ).reset_index()
    control_medians = control_medians.merge(control_kinds, on=_BLOCK, validate="one_to_one")
    treated = eligible[eligible["role"] == "treated"]
    # Null times match null times only. Report that pairing as an unrecorded time stratum.
    contrasts = treated.merge(control_medians, on=_BLOCK, how="left", validate="many_to_one")
    ambiguous = contrasts["control_conditions"] > 1
    contrasts.loc[ambiguous, "control_median"] = np.nan
    contrasts["difference"] = contrasts["well_median"] - contrasts["control_median"]
    contrasts["comparison_status"] = np.where(contrasts["control_median"].notna(), "ok", "no_matched_control")
    contrasts.loc[ambiguous, "comparison_status"] = "ambiguous_control"
    contrasts.to_csv(out / "well_contrasts.csv", index=False)
    strata = ["condition", "time_hours", "unit_system", "acquisition_group", "feature", "replicate_kind"]
    per_replicate = contrasts[contrasts["difference"].notna()].groupby(
        [*strata, "replicate_id"], dropna=False, sort=False,
    ).agg(replicate_difference=("difference", "median"), n_wells=("difference", "size")).reset_index()
    per_replicate.to_csv(out / "replicate_contrasts.csv", index=False)
    per_group = per_replicate.groupby(strata, dropna=False, sort=False).agg(
        median_difference=("replicate_difference", "median"), n_replicates=("replicate_difference", "size"),
    ).reset_index()
    plan = contrasts.groupby(strata, dropna=False, sort=False).agg(
        expected_replicates=("expected_replicates", "first"),
        distinct_expected_replicates=("expected_replicates", "nunique"),
    ).reset_index()
    per_group = per_group.merge(plan, on=strata, how="left", validate="one_to_one")
    per_group["expected_conflict"] = per_group["distinct_expected_replicates"] > 1
    per_group.loc[per_group["expected_conflict"], "expected_replicates"] = np.nan
    per_group = per_group.drop(columns="distinct_expected_replicates")
    per_group.to_csv(out / "treatment_contrasts.csv", index=False)
    return {
        "control_role": control_role, "n_well_feature_rows": len(summary),
        "n_images_unresolved": int(annotations["condition"].isna().sum()),
        "n_images_missing_replicate": int((annotations["condition"].notna() & (
            annotations["replicate_id"].isna() | annotations["replicate_kind"].isna()
        )).sum()),
        "n_unmatched_well_feature_rows": int((contrasts["comparison_status"] == "no_matched_control").sum()),
        "n_ambiguous_control_rows": int(ambiguous.sum()),
        "n_well_feature_rows_missing_time": n_time_excluded,
        "n_treatment_feature_contrasts": len(per_group),
        "status": "ok" if len(per_group) else "no_eligible_comparisons",
    }
