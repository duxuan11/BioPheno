"""Configuration diagnostics."""

import numpy as np

def save_debug(path, diagnostics):
    """Render a native ROI, distance layers, LoG detections, apparent mask and radial profile."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if "layers" not in diagnostics:
        return
    figure = Figure(figsize=(11, 3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 4)
    gray = np.ma.array(diagnostics["gray"], mask=~diagnostics["mask"])
    layer_image = axes[0].imshow(diagnostics["layers"], cmap="viridis", vmin=0, vmax=5)
    axes[0].set_title("Distance layers (rim → core)")
    figure.colorbar(layer_image, ax=axes[0], ticks=range(1, 6), shrink=0.75)
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=1)
    particles = diagnostics["particles"]
    if particles is not None and len(particles):
        axes[1].scatter(particles[:, 1], particles[:, 0], s=18, facecolors="none", edgecolors="orange")
    axes[1].set_title("LoG candidates" if particles is not None else "LoG unavailable")
    axes[2].imshow(gray, cmap="gray", vmin=0, vmax=1)
    apparent = diagnostics["apparent_lumen"]
    if apparent is not None and apparent.any():
        axes[2].imshow(np.ma.masked_where(~apparent, apparent), cmap="autumn", alpha=0.5)
    axes[2].set_title("Apparent lumen" if apparent is not None else "Apparent lumen unavailable")
    for axis in axes[:3]:
        axis.set_axis_off()
    means, stds = diagnostics["profile"].T
    axes[3].errorbar(diagnostics["midpoints"], means, yerr=stds, marker="o")
    axes[3].set(xlabel="Relative depth", ylabel="Normalized gray", title="Radial mean ± SD", xlim=(0, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)

