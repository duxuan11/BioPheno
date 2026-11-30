---
name: biopheno-prepare-manifest
description: Build a validated BioPheno experiment.json from organoid drug-screen images, instance masks, acquisition names, and Excel plate layouts. Use for image/mask pairing, image-to-well and well-to-treatment mapping, and documenting unresolved drug, control, or replicate metadata before SAC extraction.
---

# Prepare a BioPheno experiment manifest

Deliver a schema 1.0 `experiment.json`, a BioPheno validation report, and a short reconciliation of confirmed pairs, treatments and unresolved metadata. Read [the contract](../../docs/agent-interface.md) and use [the JSON Schema](../../docs/experiment.schema.json). Treat the raw assets and workbook as sources.

## Match the input files

- For exports named `<sample>_DAY<day>_<well>`, run `python skills/biopheno-prepare-manifest/scripts/inventory.py "<raw-root>"` from the repo root. The script inventories same-stem PNG/JPEG/BMP images and TIFF masks, retaining separate sample, nominal day and well fields. Review ambiguous matches and unpaired files. For another layout, derive a file-level mapping from its own evidence.
- Use the complete stem, with sample, day and well, for pairing. TIFF instance labels are the BioPheno mask input when confirmed by inspecting the file. JSON segmentation sidecars may support provenance, dimensions or label semantics. Spot-check matching shapes, numeric label type, background 0, and overlay alignment when uncertain. Use `mask_offset` only when the offset is verified.
- Keep each sample and plate distinct. Normalize well coordinates consistently, for example `B02` to `B2`. Preserve the raw names in `source_refs`. Where `DAY0/3/5/7` denotes the nominal sampling day, it can be recorded as 0/72/120/168 h. Identify it as nominal in the report. Elapsed time since treatment requires separate evidence.

## Reconstruct the plate layout

1. Find the intended plate grid and legend in the workbook. Read column numbers and row letters from the table headers. Physical well B2 means row B and column 2 in the plate grid. A cell such as worksheet `D5` may encode that well. Confirm scope before selecting among multiple worksheets or grids. Use acquisition records or a unique sample-to-layout association, and record the sheet and the cells that establish it.
2. Join **image → plate and well → code → treatment**. Resolve each code against the legend scoped to that sample and plate. Dose order can differ between workbooks. Retain original tokens in the evidence and normalize circled numerals only for matching. Record each component of a combination separately with its dose and unit. Distinguish the stated working concentration from stock preparation and viability readouts. Keep a missing compound identity or dose unresolved, including numbered drug columns without a key.
3. Save workbook provenance as `relative/file.xlsx#Sheet!D5` and additional references for the legend and headers. If a physical well maps to competing plausible layouts, use `treatment_status: "conflict"` and retain evidence and candidates. If the plate itself is uncertain, leave its ID null and report the competing assignments. Reserve `confirmed` for a supported plate-to-treatment association.
4. Record literal labels such as `空白对照`, `空白`, `对照` and `PBS` in evidence. Confirm the experiment's control role before populating `vehicle` or `untreated`. Leave replicate ID, type, and planned count empty when the design gives no explicit basis. Distinguish repeated images, repeated wells, and independent experimental replicates. A stated `N=3/5` supplies `expected_replicates` only when explicitly tied to that condition and repeat design. Likewise retain change-of-treatment notes separately when the schema's static well assignment cannot represent them.
5. Keep `pixel_size_um` null when calibration is unknown. A magnification token can be retained as `acquisition_group` when verified. Retain wells with unresolved metadata so extraction and descriptive summaries can proceed where possible.

## Validate the handoff

- BioPheno resolves image and mask paths relative to the manifest and requires them to stay below its directory. Place the manifest at an authorized common ancestor. If the raw drive is read-only, stage the selected pairs under a writable directory and retain their original paths in source references or the reconciliation. For a full batch that cannot be staged, deliver the draft and state exactly where it needs to be placed.
- Run `uv run biopheno validate <manifest> --output <validation.json>`. Resolve hard errors with evidence. Include unresolved counts and distinguish extraction readiness from drug comparison readiness.
- When requested to test, run `uv run biopheno extract <manifest> --output <new-run-directory>` on a bounded sample. Pick a confirmed single drug, a combination and an unresolved control or mapping when available. Check the exported instance table joins by `image_id`. An optional drug-only analysis should produce well summaries and disclose a missing eligible control or replicate through its result status.
