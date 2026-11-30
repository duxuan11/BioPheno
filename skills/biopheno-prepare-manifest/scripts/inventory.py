"""Inventory image/mask pairs for named drug-screen exports."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

_NAME = re.compile(
    r"(?P<sample>.+)_DAY\s*(?P<day>\d+)_(?P<row>[A-H])(?P<column>0?[1-9]|1[0-2])",
    re.IGNORECASE,
)
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
_MASK_EXTENSIONS = {".tif", ".tiff"}


def inventory(root):
    """Return candidate pairs and report omissions and ambiguity explicitly."""
    masks = defaultdict(list)
    images = defaultdict(list)
    issues = []
    workbooks = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(("~$", ".")):
            continue
        relative = path.relative_to(root).as_posix()
        extension = path.suffix.lower()
        match = _NAME.fullmatch(path.stem)
        if extension == ".xlsx":
            workbooks.append(relative)
        elif extension in _MASK_EXTENSIONS:
            masks[path.stem.casefold()].append(relative)
        elif extension in _IMAGE_EXTENSIONS:
            if match is None:
                issues.append({"code": "UNRECOGNIZED_IMAGE_NAME", "path": relative})
                continue
            images[path.stem.casefold()].append((relative, match))
    pairs = []
    used_masks = set()
    for stem, candidates in images.items():
        available = masks.get(stem, [])
        if len(candidates) != 1 or len(available) != 1:
            issues.append({
                "code": "MISSING_MASK" if not available and len(candidates) == 1 else "AMBIGUOUS_PAIR",
                "images": [path for path, _ in candidates], "masks": available,
            })
            continue
        image, match = candidates[0]
        mask = available[0]
        used_masks.add(mask)
        pairs.append({
            "sample_id": match["sample"],
            "image_id": Path(image).stem,
            "image_path": image, "mask_path": mask,
            "nominal_day": int(match["day"]),
            "well_id": f"{match['row'].upper()}{int(match['column'])}",
        })
    unmatched = sorted({path for group in masks.values() for path in group} - used_masks)
    return {"pairs": pairs, "workbooks": workbooks, "unmatched_masks": unmatched, "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("root must be an existing directory")
    print(json.dumps(inventory(args.root.resolve()), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
