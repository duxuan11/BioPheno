"""Desktop view for choosing registered features and running phenotype analysis."""

from dataclasses import asdict
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from .feature_preprocessing import PreprocessingConfig
from .feature_selection import MODES, select_features
from .phenotype import load_phenotype_inputs, preview_features, run_phenotype
from .phenotype_clustering import GraphConfig


def launch(feature_run=""):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        root = tk.Tk()
    except (ImportError, RuntimeError) as exc:
        raise ValueError("A Python installation with Tk and a desktop display is required") from exc
    except tk.TclError as exc:
        raise ValueError(f"Could not open desktop UI: {exc}") from exc
    root.title("BioPheno · SAC Phenotype Clustering")
    root.geometry("1050x760")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(2, weight=1)
    source = tk.StringVar(value=feature_run)
    output = tk.StringVar(value="output/phenotype")
    units = tk.StringVar()
    mode = tk.StringVar(value=MODES["all"])
    count = tk.StringVar(value="Selected: 0   Effective after QC: —")
    status = tk.StringVar(value="Choose an extraction run.")
    messages = Queue()
    catalog, checks = {}, {}
    controls = []
    loaded = None
    revision = 0

    inputs = ttk.Frame(root, padding=10)
    inputs.grid(row=0, column=0, sticky="ew")
    inputs.columnconfigure(1, weight=1)

    def choose(var):
        picked = filedialog.askdirectory(parent=root)
        if picked:
            var.set(str(Path(picked) / "phenotype") if var is output else picked)

    for row, (label, var) in enumerate((("Extraction run", source), ("Output directory", output))):
        ttk.Label(inputs, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(inputs, textvariable=var, width=68).grid(row=row, column=1, sticky="ew", padx=8)
        ttk.Button(inputs, text="Browse", command=lambda v=var: choose(v)).grid(row=row, column=2)

    options = ttk.Frame(root, padding=(10, 0, 10, 8))
    options.grid(row=1, column=0, sticky="ew")
    ttk.Label(options, text="Units").grid(row=0, column=0, sticky="w")
    ttk.Combobox(options, textvariable=units, values=("", "px", "um"), width=5, state="readonly").grid(
        row=0, column=1, sticky="w",
    )
    ttk.Combobox(options, textvariable=mode, values=list(MODES.values()), width=28, state="readonly").grid(
        row=0, column=2, columnspan=2, sticky="w", padx=10,
    )
    ttk.Label(options, textvariable=count).grid(row=0, column=4, columnspan=4, sticky="w")
    scales = tk.StringVar(value="zscore")
    log1p = tk.BooleanVar(value=True)
    balance = tk.BooleanVar(value=False)
    ttk.Combobox(options, textvariable=scales, values=("zscore", "robust"), width=9, state="readonly").grid(
        row=1, column=0, columnspan=2, sticky="w",
    )
    ttk.Checkbutton(options, text="Log1p", variable=log1p).grid(row=1, column=2, sticky="w")
    ttk.Checkbutton(options, text="Balance SAC modules", variable=balance).grid(row=1, column=3, sticky="w")
    params = {}
    definitions = [
        ("PCA components", "pca_components", int), ("KNN neighbors", "knn_neighbors", int),
        ("Leiden resolution", "leiden_resolution", float), ("UMAP min dist", "umap_min_dist", float),
        ("Random seed", "seed", int), ("Min coverage", "min_coverage", float),
        ("Abs. Spearman", "spearman_threshold", float), ("Outlier cutoff", "outlier_threshold", float),
        ("Min variance", "variance_threshold", float),
    ]
    defaults = {**asdict(GraphConfig()), **asdict(PreprocessingConfig())}
    graph_names = set(asdict(GraphConfig()))
    for idx, (label, name, cast) in enumerate(definitions):
        row, col = 2 + idx // 4, (idx % 4) * 2
        ttk.Label(options, text=label).grid(row=row, column=col, sticky="w", padx=(0, 4))
        var = tk.StringVar(value=str(defaults[name]))
        ttk.Entry(options, textvariable=var, width=7).grid(row=row, column=col+1, sticky="w", padx=(0, 12))
        params[name] = (var, cast)
    metric = tk.StringVar(value="euclidean")
    ttk.Label(options, text="Metric").grid(row=4, column=2, sticky="w")
    ttk.Combobox(options, textvariable=metric, values=("euclidean", "manhattan", "cosine"),
                 width=12, state="readonly").grid(row=4, column=3, columnspan=2, sticky="w")

    viewer = ttk.PanedWindow(root, orient="horizontal")
    viewer.grid(row=2, column=0, sticky="nsew", padx=10)
    feature_frame, plot_frame = ttk.Frame(viewer), ttk.Frame(viewer)
    viewer.add(feature_frame, weight=1)
    viewer.add(plot_frame, weight=1)
    canvas = tk.Canvas(feature_frame, highlightthickness=0, width=465)
    scroll = ttk.Scrollbar(feature_frame, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    canvas.pack(side="left", expand=True, fill="both")
    listing = ttk.Frame(canvas)
    canvas.create_window((0, 0), window=listing, anchor="nw")
    listing.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
    plot = ttk.Label(plot_frame, text="UMAP will appear here after a run.", anchor="center")
    plot.pack(expand=True, fill="both")
    footer = ttk.Frame(root, padding=10)
    footer.grid(row=3, column=0, sticky="ew")
    ttk.Label(footer, textvariable=status).pack(side="left")

    def get_mode():
        return next(key for key, label in MODES.items() if label == mode.get())

    def set_count(effective=None):
        n = sum(var.get() for var in checks.values())
        shown = "—" if effective is None else str(effective)
        count.set(f"Selected: {n}   Effective after QC: {shown}")

    def invalidate(*_):
        nonlocal revision
        revision += 1
        set_count()

    def apply_mode(*_):
        chosen = get_mode()
        if chosen != "custom":
            keep = set(select_features(catalog, chosen))
            for name, var in checks.items():
                var.set(name in keep)
        invalidate()

    def check_changed():
        mode.set(MODES["custom"])

    def load():
        nonlocal loaded
        try:
            if not source.get().strip():
                raise ValueError("Choose an extraction run")
            _, _, _, new_catalog, _ = load_phenotype_inputs(source.get(), units.get() or None)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            messagebox.showerror("Load failed", str(exc), parent=root)
            return
        catalog.clear()
        catalog.update(new_catalog)
        loaded = (source.get(), units.get())
        checks.clear()
        for widget in listing.winfo_children():
            widget.destroy()
        for name, meta in catalog.items():
            flag = tk.BooleanVar()
            checks[name] = flag
            ttk.Checkbutton(listing, text=f"{name}   [{meta['unit']}]", variable=flag,
                            command=check_changed).pack(anchor="w")
        if get_mode() == "custom":
            mode.set(MODES["all"])
        apply_mode()
        status.set(f"Loaded {len(catalog)} registered features.")

    def settings():
        selection = get_mode()
        prep = {"scaling": scales.get(), "log1p": log1p.get(), "balance_sac": balance.get()}
        graph = {"distance_metric": metric.get()}
        for name, (var, cast) in params.items():
            text = var.get().strip()
            (graph if name in graph_names else prep)[name] = None if name == "spearman_threshold" and not text else cast(text)
        return {"selection": selection, "custom_features": [name for name, flag in checks.items() if flag.get()]
                if selection == "custom" else [], "unit_system": units.get() or None,
                "preprocessing": prep, "graph": graph}

    def start(preview):
        try:
            if not catalog or loaded != (source.get(), units.get()):
                raise ValueError("Load the selected feature run and units first")
            if not preview and not output.get().strip():
                raise ValueError("Enter an output directory")
            config = settings()
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=root)
            return
        path, directory = source.get(), output.get()
        started = revision
        for button in controls:
            button.configure(state="disabled")
        status.set("Preparing features…")

        def worker():
            try:
                if preview:
                    _, effective = preview_features(path, config)
                    messages.put(("preview", (started, len(effective))))
                else:
                    result = run_phenotype(path, config, directory, progress=lambda step: messages.put(("progress", step)))
                    messages.put(("finish", (started, result)))
            except Exception as exc:
                messages.put(("error", str(exc)))

        Thread(target=worker, daemon=True).start()

    def poll():
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == "progress":
                    status.set(value)
                    continue
                for button in controls:
                    button.configure(state="normal")
                if kind == "error":
                    status.set("Analysis failed.")
                    messagebox.showerror("Phenotype analysis", value, parent=root)
                elif kind == "preview":
                    started, effective = value
                    if started == revision:
                        set_count(effective)
                    status.set("QC preview ready." if started == revision else "Settings changed. Preview again.")
                else:
                    started, value = value
                    if started == revision:
                        set_count(len(value["effective_features"]))
                    image_path = Path(value["analysis_path"]).parent / "umap_clusters.png"
                    img = tk.PhotoImage(file=str(image_path)).subsample(2, 2)
                    plot.configure(image=img, text="")
                    plot.image = img
                    status.set(f"{value['n_clustered_instances']} instances · {value['n_clusters']} clusters")
        except Empty:
            pass
        root.after(100, poll)

    mode.trace_add("write", apply_mode)
    for var in (source, units, scales, log1p, balance, metric, *(v for v, _ in params.values())):
        var.trace_add("write", invalidate)
    for label, command in (("Run", lambda: start(False)), ("Preview QC", lambda: start(True)), ("Load", load)):
        button = ttk.Button(footer, text=label, command=command)
        button.pack(side="right", padx=3)
        controls.append(button)
    if feature_run:
        root.after(0, load)
    root.after(100, poll)
    root.mainloop()
