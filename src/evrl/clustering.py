"""Fit driving styles to training vehicles and label every VED segment."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEED = 42
KEYS = ["veh_id", "trip", "seg"]
FEATURES = ["mean_speed", "max_speed", "accel_std", "idle_frac", "stops_per_km"]
SPLITS = ["train", "val", "test"]
SILHOUETTE_SAMPLE = 4096
BLUE = "#235d87"
ORANGE = "#a34f24"


def prepare_episodes(episodes):
    """Sort segment keys, check split integrity and validate the eligible features."""
    frame = episodes.sort_values(KEYS).reset_index(drop=True).copy()
    if frame[KEYS + ["split", "veh_type"]].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Segment identifiers must be complete and unique.")
    if set(frame["split"].astype(str)) != set(SPLITS):
        raise ValueError("Expected train, val and test in the episode splits.")
    if frame.groupby("veh_id", observed=True)["split"].nunique().gt(1).any():
        raise ValueError("A vehicle appears in multiple splits.")
    if not np.isfinite(frame["dist_km"]).all():
        raise ValueError("Missing or nonfinite segment distance.")
    eligible = frame["dist_km"].ge(0.5)
    boundary = frame["dist_km"].eq(0.5) & frame["stops_per_km"].isna()
    if boundary.any():
        frame.loc[boundary, "stops_per_km"] = frame.loc[boundary, "n_stops"] / 0.5
    if not np.isfinite(frame.loc[eligible, FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("An eligible segment has a missing or nonfinite driving feature.")
    return frame, eligible


def profile_names(centers, training):
    """Describe each center using speed and the largest standardized driving contrast."""
    limits = training["mean_speed"].quantile([1 / 3, 2 / 3]).to_numpy()
    variation = training[["accel_std", "idle_frac", "stops_per_km"]]
    contrast = (centers[variation.columns] - variation.mean()) / variation.std(ddof=0).replace(0, np.inf)
    terms = {
        "accel_std": ("steady acceleration", "variable acceleration"),
        "idle_frac": ("little idling", "frequent idling"),
        "stops_per_km": ("few stops", "frequent stops"),
    }
    names = []
    for i, speed in enumerate(centers["mean_speed"]):
        pace = ["low speed", "moderate speed", "high speed"][int(np.searchsorted(limits, speed))]
        feature = contrast.iloc[i].abs().idxmax()
        trait = terms[feature][int(contrast.iloc[i][feature] >= 0)]
        names.append(f"{pace}, {trait}")
    return names


def fit_styles(episodes):
    """Compare seven training fits, select a style count and predict eligible segments."""
    frame, eligible = prepare_episodes(episodes)
    training = frame.loc[eligible & frame["split"].eq("train"), FEATURES]
    if len(training.drop_duplicates()) < 8:
        raise ValueError("At least eight distinct eligible training profiles are required.")
    scaler = StandardScaler().fit(training)
    x_train = scaler.transform(training)
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(training), min(SILHOUETTE_SAMPLE, len(training)), replace=False))
    models = {}
    rows = []
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(x_train)
            centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
            names = profile_names(centers, training)
            rows.append({
                "k": k,
                "silhouette": silhouette_score(x_train[sample], model.labels_[sample]),
                "inertia": model.inertia_,
                "distinct_descriptions": len(set(names)),
            })
            models[k] = (model, centers, names)
    diagnostics = pd.DataFrame(rows).set_index("k")

    # The elbow is the largest drop below the line joining k=2 and k=8.
    inertias = diagnostics["inertia"]
    straight_line = np.linspace(inertias.iloc[0], inertias.iloc[-1], len(inertias))
    elbow = int((straight_line - inertias).idxmax())
    candidates = diagnostics.loc[3:5].copy()
    distinct = candidates["distinct_descriptions"].eq(candidates.index)
    if distinct.any():
        candidates = candidates.loc[distinct]
    close = candidates.loc[candidates["silhouette"].ge(candidates["silhouette"].max() - 0.01)]
    k = min(close.index, key=lambda n: (abs(n - elbow), n))
    model, centers, names = models[k]

    # Keep cluster numbers stable and interpretable: 0 has the lowest mean speed.
    order = np.argsort(centers["mean_speed"].to_numpy(), kind="stable")
    numbers = np.empty(k, dtype=int)
    numbers[order] = np.arange(k)
    names = [name if names.count(name) == 1 else f"{name} ({speed:.1f} m/s)"
             for name, speed in zip(names, centers["mean_speed"])]

    x = scaler.transform(frame.loc[eligible, FEATURES])
    predictions = model.predict(x)
    assigned = frame[KEYS + ["split", "veh_type"]].copy()
    assigned["cluster"] = -1
    assigned["cluster_name"] = "too_short"
    assigned.loc[eligible, "cluster"] = numbers[predictions]
    assigned.loc[eligible, "cluster_name"] = np.array(names)[predictions]

    distances = np.linalg.norm(x - model.cluster_centers_[predictions], axis=1)
    ranked = assigned.loc[eligible, KEYS + ["split", "cluster", "cluster_name"]].copy()
    ranked["center_distance"] = distances
    representatives = ranked.sort_values(["cluster", "center_distance"] + KEYS).drop_duplicates("cluster")
    groups = pd.concat([assigned.loc[eligible], frame.loc[eligible, FEATURES]], axis=1)
    keys = ["cluster", "cluster_name"]
    means = groups.groupby(keys, observed=True)[FEATURES].mean()
    counts = groups.groupby(keys + ["split"], observed=True).size().unstack(fill_value=0)
    profiles = means.join(counts.reindex(columns=SPLITS, fill_value=0).astype(int)).reset_index()
    profiles["total"] = profiles[SPLITS].sum(axis=1)
    selection = (
        f"I chose k = {k} from the three- to five-style fits, prioritizing distinct speed and driving "
        f"descriptions and then training silhouette (selected score {diagnostics.loc[k, 'silhouette']:.3f}). "
        f"For scores within 0.01, I favored the fit closest to the inertia elbow at k = {elbow}."
    )
    return assigned, profiles, diagnostics, representatives.reset_index(drop=True), selection


def plot_selection(diagnostics, k):
    """Plot training silhouette and inertia over the full range of cluster counts."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, col, label in zip(axes, ("silhouette", "inertia"),
                              ("Mean silhouette (unitless)", "Inertia (squared standard units)")):
        ax.plot(diagnostics.index, diagnostics[col], marker="o", color=BLUE)
        ax.scatter(k, diagnostics.loc[k, col], s=95, facecolor=ORANGE, edgecolor="white",
                   zorder=3, label=f"Selected k = {k}")
        ax.set(xlabel="Number of clusters (k)", ylabel=label, xticks=diagnostics.index)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    return fig


def read_examples(project, representatives):
    """Fetch only the representative speed traces using Parquet predicate filters."""
    filters = [[(key, "=", getattr(row, key)) for key in ["split"] + KEYS]
               for row in representatives.itertuples(index=False)]
    path = Path(project) / "data/parquet/timeseries"
    return pd.read_parquet(path, columns=KEYS + ["t", "speed_mps"], filters=filters, engine="pyarrow")


def plot_examples(representatives, traces):
    """Plot each nearest segment on a shared speed scale and its own elapsed-time axis."""
    fig, axes = plt.subplots(len(representatives), 1, sharey=True, squeeze=False,
                             figsize=(9, 2.3 * len(representatives)), layout="constrained")
    grouped = traces.groupby(KEYS, observed=True)
    max_speed_kmh = max(1.0, float(traces["speed_mps"].max()) * 3.6)
    for ax, row in zip(axes[:, 0], representatives.itertuples(index=False)):
        key = tuple(getattr(row, name) for name in KEYS)
        trace = grouped.get_group(key).sort_values("t")
        if trace["t"].duplicated().any() or trace[["t", "speed_mps"]].isna().any().any():
            raise ValueError(f"Missing speed or invalid time index in segment {key}.")
        ax.plot(trace["t"] / 60, trace["speed_mps"] * 3.6, color=BLUE, linewidth=1.3)
        ax.set_title(f"{row.cluster}. {row.cluster_name}    |    vehicle {row.veh_id}, "
                     f"trip {row.trip}, segment {row.seg} ({row.split})", loc="left", fontsize=10)
        ax.set(xlabel="Time since segment start (min)", ylabel="Speed (km/h)",
               ylim=(0, max_speed_kmh * 1.05))
        ax.grid(axis="y", alpha=0.22)
    return fig


def write_labels(project, labels):
    """Write one Parquet part and verify its contents before publishing the labels."""
    folder = Path(project) / "data/parquet/episode_clusters"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "part-00000.parquet"
    other_parts = set(folder.rglob("*.parquet")) - {final}
    if other_parts:
        raise FileExistsError(f"Other Parquet parts already exist in {folder}.")
    with NamedTemporaryFile(dir=folder, prefix=".labels-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        labels.to_parquet(temporary, index=False, engine="pyarrow")
        pd.testing.assert_frame_equal(pd.read_parquet(temporary), labels)
        os.replace(temporary, final)
    finally:
        temporary.unlink(missing_ok=True)
    return final
