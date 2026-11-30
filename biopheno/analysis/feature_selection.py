"""Select ordered SAC columns using their exported metadata."""

MODES = {
    "all": "All Features",
    "shape": "Shape Only",
    "appearance": "Appearance Only",
    "configuration": "Configuration Only",
    "exclude_absolute_size": "Exclude Absolute Size Features",
    "size_only": "Size Features Only",
    "custom": "Custom Features",
}
_CATEGORIES = {"shape": "S", "appearance": "A", "configuration": "C"}


def select_features(catalog, mode="all", custom_features=()):
    if mode not in MODES:
        raise ValueError(f"Unknown feature selection mode: {mode}")
    if mode == "custom":
        if isinstance(custom_features, str) or not custom_features:
            raise ValueError("Select at least one custom feature")
        unknown = set(custom_features) - catalog.keys()
        if unknown:
            raise ValueError(f"Unknown features: {', '.join(sorted(unknown))}")
        return [name for name in catalog if name in custom_features]
    if mode in _CATEGORIES:
        return [name for name, metadata in catalog.items() if metadata["category"] == _CATEGORIES[mode]]
    if mode in ("exclude_absolute_size", "size_only"):
        return [name for name, metadata in catalog.items()
                if bool(metadata.get("absolute_size")) == (mode == "size_only")]
    return list(catalog)
