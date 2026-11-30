"""Command-line interface to BioPheno's deterministic tool functions."""

import argparse
import json
from pathlib import Path
import sys

from biopheno.analysis import analyze_features
from biopheno.extract import extract_features
from biopheno.manifest import discover_manifest, read_json, validate_manifest, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="biopheno")
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover", help="Create a manifest from the legacy filename convention")
    discover.add_argument("images", type=Path)
    discover.add_argument("masks", type=Path)
    discover.add_argument("--output", type=Path, required=True)
    discover.add_argument("--experiment-id", required=True)
    discover.add_argument("--mask-kind", choices=("instance_labels", "binary"), default="instance_labels")
    validate = commands.add_parser("validate", help="Validate an experiment manifest")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--output", type=Path)
    extract = commands.add_parser("extract", help="Create immutable SAC features and QC artifacts")
    extract.add_argument("manifest", type=Path)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--config", type=Path)
    extract.add_argument("--allow-partial", action="store_true")
    extract.add_argument("--workers", type=int, default=1)
    extract.add_argument("--preview-per-image", type=int, default=0)
    analyze = commands.add_parser("analyze", help="Analyze features against an experiment manifest")
    analyze.add_argument("feature_run", type=Path)
    analyze.add_argument("manifest", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--config", type=Path)
    phenotype = commands.add_parser("phenotype", help="Run SAC feature QC, PCA graph, Leiden and UMAP")
    phenotype.add_argument("feature_run", type=Path)
    phenotype.add_argument("--output", type=Path, required=True)
    phenotype.add_argument("--config", type=Path)
    ui = commands.add_parser("phenotype-ui", help="Open the desktop feature selector and phenotype analysis")
    ui.add_argument("feature_run", nargs="?", default="")
    args = parser.parse_args(argv)
    try:
        if args.command == "discover":
            result = discover_manifest(args.images, args.masks, args.output, experiment_id=args.experiment_id,
                                       mask_kind=args.mask_kind)
        elif args.command == "validate":
            result = validate_manifest(args.manifest)
            if args.output:
                write_json(args.output, result)
        elif args.command == "extract":
            result = extract_features(
                args.manifest, read_json(args.config) if args.config else None, args.output,
                allow_partial=args.allow_partial, workers=args.workers, preview_limit=args.preview_per_image,
            )
            result = {key: result[key] for key in ("status", "run_path", "n_instances")}
        elif args.command == "analyze":
            result = analyze_features(
                args.feature_run, args.manifest, read_json(args.config) if args.config else None, args.output,
            )
        elif args.command == "phenotype":
            from biopheno.analysis.phenotype import run_phenotype

            result = run_phenotype(
                args.feature_run, read_json(args.config) if args.config else None, args.output,
                progress=lambda stage: print(stage, file=sys.stderr, flush=True),
            )
        else:
            from biopheno.analysis.phenotype_ui import launch

            launch(args.feature_run)
            return 0
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result.get("valid", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
