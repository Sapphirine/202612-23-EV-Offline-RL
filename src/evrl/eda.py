"""Task 2 (Ala): data figures and tables for the EV offline RL project.

Every public function takes either a Spark DataFrame or a pandas DataFrame, so the
same code runs on the full Drive data in Colab and on small local samples in tests.
Spark is only imported when a Spark DataFrame is passed in.

Outputs (all under outputs/eda/, figures at 150 dpi):
    retention_funnel.png, hours_miles_by_type.png, distributions.png, gps_map.png,
    battery_coverage.csv                                  <- required deliverables
    speed_accel_density.png, oat_distribution.png, split_shift.csv,
    data_quality.csv, eda_summary.json                    <- extra analysis
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # safe in Colab and headless runs; notebooks still display saved PNGs
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.patches  # noqa: E402

SEED = 42
DPI = 150
MPS_TO_KMH = 3.6
M_PER_MILE = 1609.344
TYPE_ORDER = ["EV", "PHEV", "HEV", "ICE"]
TYPE_COLORS = {"EV": "#1b9e77", "PHEV": "#7570b3", "HEV": "#d95f02", "ICE": "#666666"}
SPLIT_ORDER = ["train", "val", "test"]
BATTERY_COLS = ["hv_current_a", "hv_voltage_v", "hv_soc_pct"]
BATTERY_SHORT = {"hv_current_a": "current", "hv_voltage_v": "voltage", "hv_soc_pct": "soc"}


# --------------------------------------------------------------------------- helpers
def _is_spark(df) -> bool:
    """True if df is a Spark DataFrame (has toPandas and rdd)."""
    return hasattr(df, "toPandas") and hasattr(df, "rdd")


def _ensure_dir(path: str) -> str:
    """Create the parent folder of path (or path itself if it has no extension)."""
    folder = path if os.path.splitext(path)[1] == "" else os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    return path


def _savefig(fig, path: str) -> str:
    """Save a figure at 150 dpi with tight bounds and close it."""
    _ensure_dir(path)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _style_axes(ax) -> None:
    """Light, consistent axis styling for all figures."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def _thousands(ax, axis: str = "x") -> None:
    """Format an axis with thousands separators."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def _find_col(df: pd.DataFrame, include: Iterable[str], exclude: Iterable[str] = (),
              required: bool = True) -> Optional[str]:
    """Find the first column whose lowercase name contains all `include` and no `exclude` words."""
    for c in df.columns:
        low = str(c).lower()
        if all(k in low for k in include) and not any(k in low for k in exclude):
            return c
    if required:
        raise KeyError(f"No column containing {list(include)} (excluding {list(exclude)}) "
                       f"in {list(df.columns)}")
    return None


def _order_types(types: Iterable[str]) -> List[str]:
    """Vehicle types in EV, PHEV, HEV, ICE order, then anything unexpected."""
    types = [t for t in pd.unique(pd.Series(list(types))) if pd.notna(t)]
    return [t for t in TYPE_ORDER if t in types] + sorted(t for t in types if t not in TYPE_ORDER)


# --------------------------------------------------------------------------- 1. retention
def load_retention(path: str) -> pd.DataFrame:
    """Read retention.csv into columns stage/rows/trips, dropping rerun duplicates."""
    raw = pd.read_csv(path)
    stage = next(c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c]))
    rows = _find_col(raw, ["row"])
    trips = _find_col(raw, ["trip"])
    df = raw[[stage, rows, trips]].rename(columns={stage: "stage", rows: "rows", trips: "trips"})
    # The handoff warns that retention logs duplicate when a cell is rerun: keep the first
    # occurrence of each stage, in original order.
    df = df.drop_duplicates(subset="stage", keep="first").reset_index(drop=True)
    df["rows"] = df["rows"].astype("int64")
    df["trips"] = df["trips"].astype("int64")
    df["rows_pct"] = 100.0 * df["rows"] / df["rows"].iloc[0]
    df["trips_pct"] = 100.0 * df["trips"] / df["trips"].iloc[0]
    df["rows_dropped"] = (-df["rows"].diff()).fillna(0).astype("int64")
    df["trips_dropped"] = (-df["trips"].diff()).fillna(0).astype("int64")
    return df


def check_retention(df: pd.DataFrame) -> List[str]:
    """Return human-readable warnings: increases between stages and stages that dropped nothing."""
    warnings = []
    for i in range(1, len(df)):
        prev, cur = df.iloc[i - 1], df.iloc[i]
        if cur["rows"] > prev["rows"] or cur["trips"] > prev["trips"]:
            warnings.append(f"Stage '{cur['stage']}' has MORE rows/trips than the stage before it.")
        elif cur["rows"] == prev["rows"] and cur["trips"] == prev["trips"]:
            warnings.append(f"Stage '{cur['stage']}' removed 0 rows and 0 trips "
                            f"(check the filter ran, or say so on the slide).")
    return warnings


def plot_retention_funnel(retention: pd.DataFrame, out_path: str) -> str:
    """Two-panel horizontal funnel of rows and trips kept at each ETL stage."""
    df = retention.copy()
    labels = [str(s) for s in df["stage"]]
    y = np.arange(len(df))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.65 * len(df) + 1.8), sharey=True)
    for ax, col, unit, color in [(axes[0], "rows", "millions of rows", "#3b75af"),
                                 (axes[1], "trips", "trips", "#e1812c")]:
        scale = 1e6 if col == "rows" else 1.0
        vals = df[col].values / scale
        ax.barh(y, vals, color=color, alpha=0.85, height=0.6)
        for yi, v, pct, drop in zip(y, vals, df[f"{col}_pct"], df[f"{col}_dropped"]):
            txt = f"{v:,.2f}" if col == "rows" else f"{v:,.0f}"
            txt += f"  ({pct:.2f}%)" if pct >= 99 else f"  ({pct:.1f}%)"
            if drop > 0:
                txt += f"  −{drop:,}"
            ax.text(v, yi, "  " + txt, va="center", fontsize=8.5)
        ax.set_xlim(0, vals.max() * 1.55)
        ax.set_xlabel(f"Kept ({unit})")
        ax.set_title(f"{col.capitalize()} retained", fontsize=11, loc="left")
        _thousands(ax, "x") if col == "trips" else None
        _style_axes(ax)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", color="#e5e5e5", linewidth=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    fig.suptitle("VED cleaning and resampling funnel (percent of raw, and count removed by the stage)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return _savefig(fig, out_path)


# --------------------------------------------------------------------------- 2. hours & miles
def load_retention_by_type(path: str) -> pd.DataFrame:
    """Read retention_by_type.csv into veh_type + hours_raw/hours_kept/miles_raw/miles_kept."""
    raw = pd.read_csv(path)
    tcol = next((c for c in raw.columns if "type" in str(c).lower()), None) or \
        next(c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c]))
    raw = raw.drop_duplicates(subset=tcol, keep="first")
    out = pd.DataFrame({"veh_type": raw[tcol].astype(str).values})
    for qty in ["hour", "mile"]:
        cols = [c for c in raw.columns if qty in str(c).lower() and "pct" not in str(c).lower()
                and "%" not in str(c) and "frac" not in str(c).lower()]
        rawc = next((c for c in cols if "raw" in str(c).lower() or "before" in str(c).lower()), None)
        keptc = next((c for c in cols if any(k in str(c).lower()
                                             for k in ["kept", "clean", "after", "final", "1hz"])), None)
        if keptc is None and rawc is not None:
            keptc = next((c for c in cols if c != rawc), None)
        if keptc is None and len(cols) == 1:
            keptc = cols[0]
        out[f"{qty}s_raw"] = raw[rawc].values if rawc is not None else np.nan
        out[f"{qty}s_kept"] = raw[keptc].values if keptc is not None else np.nan
    order = _order_types(out["veh_type"])
    out["veh_type"] = pd.Categorical(out["veh_type"], categories=order, ordered=True)
    return out.sort_values("veh_type").reset_index(drop=True)


def hours_miles_from_timeseries(ts) -> pd.DataFrame:
    """Kept hours (1 Hz rows / 3600) and miles (integrated speed) per vehicle type from timeseries."""
    if _is_spark(ts):
        from pyspark.sql import functions as F
        pdf = (ts.groupBy("veh_type")
                 .agg(F.count(F.lit(1)).alias("seconds"),
                      F.sum("speed_mps").alias("meters"),
                      F.countDistinct("veh_id").alias("vehicles"))
                 .toPandas())
    else:
        pdf = (ts.groupby("veh_type")
                 .agg(seconds=("speed_mps", "size"), meters=("speed_mps", "sum"),
                      vehicles=("veh_id", "nunique"))
                 .reset_index())
    pdf["hours_kept_ts"] = pdf["seconds"] / 3600.0
    pdf["miles_kept_ts"] = pdf["meters"] / M_PER_MILE
    return pdf[["veh_type", "vehicles", "hours_kept_ts", "miles_kept_ts"]]


def plot_hours_miles_by_type(by_type: pd.DataFrame, out_path: str) -> str:
    """Grouped bars of raw vs kept driving hours and miles per vehicle type, with % kept."""
    df = by_type.copy()
    types = [str(t) for t in df["veh_type"]]
    x = np.arange(len(types))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, qty, unit in [(axes[0], "hours", "hours"), (axes[1], "miles", "miles")]:
        raw, kept = df[f"{qty}_raw"].astype(float), df[f"{qty}_kept"].astype(float)
        have_raw = raw.notna().all()
        w = 0.38 if have_raw else 0.6
        if have_raw:
            ax.bar(x - w / 2, raw, w, color="#c9c9c9", label="Raw")
        bars = ax.bar(x + (w / 2 if have_raw else 0), kept, w,
                      color=[TYPE_COLORS.get(t, "#3b75af") for t in types], label="Kept")
        for i, b in enumerate(bars):
            txt = f"{kept.iloc[i]:,.0f}"
            if have_raw and raw.iloc[i] > 0:
                txt += f"\n{100 * kept.iloc[i] / raw.iloc[i]:.0f}% kept"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt,
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(types)
        ax.set_xlabel("Vehicle type")
        ax.set_ylabel(f"Driving {unit}")
        _thousands(ax, "y")
        top = np.nanmax(np.r_[raw.values, kept.values])
        ax.set_ylim(0, top * 1.22)
        tot_k = kept.sum()
        title = f"Driving {unit} — {tot_k:,.0f} kept"
        if have_raw:
            title += f" of {raw.sum():,.0f} raw ({100 * tot_k / raw.sum():.0f}%)"
        ax.set_title(title, fontsize=11, loc="left")
        _style_axes(ax)
        if have_raw:
            ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return _savefig(fig, out_path)


# --------------------------------------------------------------------------- 3. distributions
def sample_timeseries(ts, fraction: float, columns: Optional[List[str]] = None,
                      seed: int = SEED) -> pd.DataFrame:
    """Uniform row sample of timeseries (Spark .sample or pandas .sample) returned as pandas."""
    if _is_spark(ts):
        sdf = ts.select(*columns) if columns else ts
        return sdf.sample(withReplacement=False, fraction=fraction, seed=seed).toPandas()
    pdf = ts[columns] if columns else ts
    return pdf.sample(frac=fraction, random_state=seed).reset_index(drop=True)


def plot_distributions(sample: pd.DataFrame, episodes: pd.DataFrame, out_path: str,
                       frac: float = 0.01) -> Dict:
    """2x2 panel: speed, acceleration (log y), segment duration (log x), mean speed by vehicle type."""
    s = sample.copy()
    stats: Dict = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))

    # (a) speed
    ax = axes[0, 0]
    v = s["speed_mps"].dropna()
    ax.hist(v, bins=np.arange(0, max(36.0, float(v.quantile(0.999)) + 1), 0.5),
            color="#3b75af", alpha=0.9)
    stopped = float((v < 0.5).mean())
    moving = v[v >= 0.5]
    ax.axvline(moving.median(), color="k", ls="--", lw=1)
    ax.text(moving.median(), ax.get_ylim()[1] * 0.92, f"  median while moving\n  {moving.median():.1f} m/s "
            f"({moving.median() * MPS_TO_KMH:.0f} km/h)", fontsize=8.5, va="top")
    ax.set_xlabel("Speed, 5 s smoothed (m/s)")
    ax.set_ylabel("Seconds in sample")
    ax.set_title(f"(a) Speed — {100 * stopped:.0f}% of seconds stopped (<0.5 m/s)", loc="left", fontsize=10.5)
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * MPS_TO_KMH, lambda x: x / MPS_TO_KMH))
    sec.set_xlabel("km/h", fontsize=8.5)
    _style_axes(ax)
    stats.update(speed_stopped_frac=stopped, speed_moving_median_mps=float(moving.median()),
                 speed_p95_mps=float(v.quantile(0.95)), speed_max_mps=float(v.max()))

    # (b) acceleration, log scale so the tails are visible
    ax = axes[0, 1]
    a = s["accel_mps2"].dropna()
    ax.hist(a, bins=np.arange(-5.0, 5.05, 0.1), color="#e1812c", alpha=0.9)
    ax.set_yscale("log")
    out_frac = float(s["accel_outlier"].astype(bool).mean()) if "accel_outlier" in s else np.nan
    hard = float((a.abs() > 3.0).mean())
    ax.set_xlabel("Acceleration, clipped to ±5 (m/s²)")
    ax.set_ylabel("Seconds in sample (log scale)")
    ttl = f"(b) Acceleration — std {a.std():.2f} m/s², |a|>3: {100 * hard:.2f}%"
    if not np.isnan(out_frac):
        ttl += f", flagged outliers: {100 * out_frac:.2f}%"
    ax.set_title(ttl, loc="left", fontsize=10.5)
    _style_axes(ax)
    stats.update(accel_std=float(a.std()), accel_abs_gt3_frac=hard, accel_outlier_frac=out_frac)

    # (c) segment duration (all segments, from episodes)
    ax = axes[1, 0]
    d_min = episodes["duration_s"].dropna() / 60.0
    bins = np.logspace(np.log10(max(d_min.min(), 1.0)), np.log10(d_min.max()) + 0.01, 50)
    ax.hist(d_min, bins=bins, color="#55a868", alpha=0.9)
    ax.set_xscale("log")
    ticks = [t for t in [2, 5, 10, 20, 50, 100, 200, 500] if d_min.min() * 0.8 <= t <= d_min.max() * 1.2]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(d_min.median(), color="k", ls="--", lw=1)
    ax.text(d_min.median(), ax.get_ylim()[1] * 0.92, f"  median {d_min.median():.1f} min", fontsize=8.5, va="top")
    ax.set_xlabel("Segment duration (minutes, log scale)")
    ax.set_ylabel("Segments")
    ax.set_title(f"(c) Segment duration — {len(d_min):,} segments, all ≥ 2 min", loc="left", fontsize=10.5)
    _style_axes(ax)
    stats.update(n_segments=int(len(d_min)), duration_median_min=float(d_min.median()),
                 duration_p90_min=float(d_min.quantile(0.9)))

    # (d) per-segment mean speed by vehicle type: shows driving profiles are comparable across types
    ax = axes[1, 1]
    if "veh_type" in episodes.columns:
        ep = episodes[episodes["dist_km"] >= 0.5] if "dist_km" in episodes else episodes
        types = _order_types(ep["veh_type"])
        data = [ep.loc[ep["veh_type"] == t, "mean_speed"].dropna().values for t in types]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.55)
        ax.set_xticks(range(1, len(types) + 1))
        ax.set_xticklabels([f"{t}\n(n={len(d):,})" for t, d in zip(types, data)])
        for patch, t in zip(bp["boxes"], types):
            patch.set_facecolor(TYPE_COLORS.get(t, "#3b75af"))
            patch.set_alpha(0.75)
        ax.set_ylabel("Segment mean speed (m/s)")
        ax.set_xlabel("Vehicle type (segments ≥ 0.5 km)")
        ax.set_title("(d) Segment mean speed by vehicle type", loc="left", fontsize=10.5)
    else:
        ax.axis("off")
    _style_axes(ax)

    fig.suptitle(f"Driving data distributions (a–b: {100 * frac:g}% sample of 1 Hz rows, seed 42, "
                 f"n={len(s):,}; c–d: all segments)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    _savefig(fig, out_path)
    return stats


def plot_speed_accel_density(sample: pd.DataFrame, out_path: str, frac: float = 0.01) -> str:
    """Hexbin of speed vs acceleration (moving seconds) — the operating region the simulator sees."""
    s = sample[(sample["speed_mps"] >= 0.5)].dropna(subset=["speed_mps", "accel_mps2"])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    hb = ax.hexbin(s["speed_mps"], s["accel_mps2"], gridsize=60, bins="log", cmap="viridis",
                   extent=(0, max(35, s["speed_mps"].quantile(0.999)), -4, 4), mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Seconds in sample (log)")
    # Power demand scales roughly with v * a; mark a 40 kW inertial-power contour for a 1,500 kg car.
    vv = np.linspace(1, 35, 200)
    for p_kw, ls in [(40, "--"), (-40, ":")]:
        ax.plot(vv, p_kw * 1000 / (1500 * vv), color="#d62728", ls=ls, lw=1.4)
    box = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5)
    ax.text(26, 40e3 / (1500 * 26) + 0.35, "m·a·v = +40 kW (1,500 kg)", color="#d62728", fontsize=8,
            ha="center", bbox=box)
    ax.text(26, -40e3 / (1500 * 26) - 0.5, "−40 kW (regen side)", color="#d62728", fontsize=8,
            ha="center", bbox=box)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("Speed (m/s)")
    ax.set_ylabel("Acceleration (m/s²)")
    ax.set_title(f"Speed–acceleration operating region (moving seconds, {100 * frac:g}% sample)", loc="left", fontsize=11)
    return _savefig(fig, out_path)


# --------------------------------------------------------------------------- 4. GPS map
def plot_gps_map(points: pd.DataFrame, out_path: str, trim_quantile: float = 0.001,
                 frac: float = 0.005) -> Dict:
    """Two-panel GPS map coloured by speed: full study area and a zoom on the dense core (5–95% box)."""
    p = points.dropna(subset=["lat", "lon", "speed_mps"]).copy()
    n0 = len(p)
    lo_lat, hi_lat = p["lat"].quantile([trim_quantile, 1 - trim_quantile])
    lo_lon, hi_lon = p["lon"].quantile([trim_quantile, 1 - trim_quantile])
    p = p[p["lat"].between(lo_lat, hi_lat) & p["lon"].between(lo_lon, hi_lon)]
    p["kmh"] = p["speed_mps"] * MPS_TO_KMH
    p = p.sort_values("kmh")  # fast roads drawn on top
    vmax = float(np.ceil(p["kmh"].quantile(0.99) / 10) * 10)
    lat0 = float(p["lat"].median())
    kx, ky = 111.32 * np.cos(np.deg2rad(lat0)), 110.57  # km per degree lon / lat
    core = (p["lat"].quantile([0.05, 0.95]).values, p["lon"].quantile([0.05, 0.95]).values)
    full_w = (p["lon"].max() - p["lon"].min()) * kx
    full_h = (p["lat"].max() - p["lat"].min()) * ky
    two = max(full_w, full_h) > 25.0  # zoom panel only helps when long highway trips stretch the extent
    if two:
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    else:
        fig, ax1 = plt.subplots(figsize=(9.5, 9))
        axes = [ax1]
    sc = None
    for ax, zoom in zip(axes, [False, True]):
        q = p
        if zoom:
            q = p[p["lat"].between(*core[0]) & p["lon"].between(*core[1])]
        sc = ax.scatter(q["lon"], q["lat"], c=q["kmh"], s=0.6 if zoom else 0.35, cmap="plasma",
                        vmin=0, vmax=vmax, alpha=0.7, linewidths=0, rasterized=True)
        ax.set_facecolor("#111111")
        ax.set_aspect(1.0 / np.cos(np.deg2rad(lat0)))
        w = (q["lon"].max() - q["lon"].min()) * kx
        h = (q["lat"].max() - q["lat"].min()) * ky
        ax.set_title(("(b) Dense core (central 90% of lat and lon)" if zoom else
                      ("(a) Full study area" if two else "Study area"))
                     + f" — {w:.0f} × {h:.0f} km, {len(q):,} pts", loc="left", fontsize=10.5)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        if not zoom and two:
            ax.add_patch(matplotlib.patches.Rectangle((core[1][0], core[0][0]), core[1][1] - core[1][0],
                                                      core[0][1] - core[0][0], fill=False,
                                                      ec="white", lw=1, ls="--"))
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.015)
    cb.set_label("Speed (km/h)")
    fig.suptitle(f"VED GPS points coloured by speed ({100 * frac:g}% sample of 1 Hz rows, seed 42;\n"
                 f"{n0 - len(p):,} outlier points beyond the {100 * trim_quantile:g}/{100 - 100 * trim_quantile:g} "
                 f"percentiles removed)", fontsize=11.5, x=0.01, ha="left", y=0.98 if two else 0.93)
    _savefig(fig, out_path)
    width_km = (p["lon"].max() - p["lon"].min()) * kx
    height_km = (p["lat"].max() - p["lat"].min()) * ky
    return {"gps_points_plotted": int(len(p)), "gps_points_trimmed": int(n0 - len(p)),
            "gps_extent_km": [round(float(width_km), 1), round(float(height_km), 1)]}


# --------------------------------------------------------------------------- 5. battery coverage
def battery_coverage(ts) -> pd.DataFrame:
    """Share of 1 Hz seconds with each battery signal present (non-null, non-NaN), by vehicle type."""
    if _is_spark(ts):
        from pyspark.sql import functions as F

        def present(c):
            return F.sum(F.when(F.col(c).isNotNull() & ~F.isnan(F.col(c)), 1).otherwise(0))

        all3 = F.sum(F.when(F.col("hv_current_a").isNotNull() & ~F.isnan("hv_current_a")
                            & F.col("hv_voltage_v").isNotNull() & ~F.isnan("hv_voltage_v")
                            & F.col("hv_soc_pct").isNotNull() & ~F.isnan("hv_soc_pct"), 1).otherwise(0))
        pdf = (ts.groupBy("veh_type")
                 .agg(F.countDistinct("veh_id").alias("vehicles"),
                      F.count(F.lit(1)).alias("seconds"),
                      *[present(c).alias(f"sec_{c}") for c in BATTERY_COLS],
                      all3.alias("sec_all_battery"))
                 .toPandas())
    else:
        g = ts.assign(**{f"sec_{c}": ts[c].notna().astype(int) for c in BATTERY_COLS})
        g["sec_all_battery"] = ts[BATTERY_COLS].notna().all(axis=1).astype(int)
        pdf = g.groupby("veh_type").agg(
            vehicles=("veh_id", "nunique"), seconds=("veh_id", "size"),
            **{f"sec_{c}": (f"sec_{c}", "sum") for c in BATTERY_COLS},
            sec_all_battery=("sec_all_battery", "sum")).reset_index()
    out = pd.DataFrame({"veh_type": pdf["veh_type"], "vehicles": pdf["vehicles"].astype(int),
                        "seconds": pdf["seconds"].astype("int64"),
                        "hours": (pdf["seconds"] / 3600).round(1),
                        "seconds_with_battery_data": pdf["sec_all_battery"].astype("int64")})
    out["share_with_battery_data_pct"] = (100 * out["seconds_with_battery_data"] / out["seconds"]).round(2)
    for c in BATTERY_COLS:
        out[f"share_{BATTERY_SHORT[c]}_pct"] = (100 * pdf[f"sec_{c}"] / pdf["seconds"]).round(2).values
    total = out[["vehicles", "seconds", "seconds_with_battery_data"]].sum()
    tot_row = {"veh_type": "ALL", "vehicles": int(total["vehicles"]), "seconds": int(total["seconds"]),
               "hours": round(total["seconds"] / 3600, 1),
               "seconds_with_battery_data": int(total["seconds_with_battery_data"]),
               "share_with_battery_data_pct": round(100 * total["seconds_with_battery_data"] / total["seconds"], 2)}
    for c in BATTERY_COLS:
        tot_row[f"share_{BATTERY_SHORT[c]}_pct"] = round(100 * pdf[f"sec_{c}"].sum() / total["seconds"], 2)
    order = _order_types(out["veh_type"])
    out["veh_type"] = pd.Categorical(out["veh_type"], categories=order, ordered=True)
    out = out.sort_values("veh_type")
    out["veh_type"] = out["veh_type"].astype(str)
    return pd.concat([out, pd.DataFrame([tot_row])], ignore_index=True)


def battery_signal_stats(ts) -> pd.DataFrame:
    """Percentiles of logged pack voltage, current and SOC by vehicle type (rows with battery data only)."""
    cols = ["veh_type"] + BATTERY_COLS
    if _is_spark(ts):
        from pyspark.sql import functions as F
        sub = ts.select(*cols).where(F.col("hv_current_a").isNotNull() & ~F.isnan("hv_current_a"))
        aggs = []
        for c in BATTERY_COLS:
            aggs.append(F.expr(f"percentile_approx({c}, array(0.01, 0.5, 0.99), 1000)").alias(c))
        aggs.append(F.avg(F.when(F.col("hv_soc_pct") == 0, 1.0).otherwise(0.0)).alias("soc0"))
        aggs.append(F.avg(F.when(F.col("hv_current_a") < 0, 1.0).otherwise(0.0)).alias("neg"))
        aggs.append(F.count(F.lit(1)).alias("seconds"))
        pdf = sub.groupBy("veh_type").agg(*aggs).toPandas()
        rows = []
        for _, r in pdf.iterrows():
            row = {"veh_type": r["veh_type"], "seconds": int(r["seconds"])}
            for c in BATTERY_COLS:
                for q, v in zip(["p01", "p50", "p99"], r[c]):
                    row[f"{BATTERY_SHORT[c]}_{q}"] = round(float(v), 2)
            row["soc_eq_0_pct"] = round(100 * r["soc0"], 2)
            row["current_negative_pct"] = round(100 * r["neg"], 2)
            rows.append(row)
        return pd.DataFrame(rows)
    sub = ts.loc[ts["hv_current_a"].notna(), cols]
    rows = []
    for t, g in sub.groupby("veh_type", observed=True):
        row = {"veh_type": t, "seconds": len(g)}
        for c in BATTERY_COLS:
            for q, v in zip(["p01", "p50", "p99"], g[c].quantile([0.01, 0.5, 0.99])):
                row[f"{BATTERY_SHORT[c]}_{q}"] = round(float(v), 2)
        row["soc_eq_0_pct"] = round(100 * float((g["hv_soc_pct"] == 0).mean()), 2)
        row["current_negative_pct"] = round(100 * float((g["hv_current_a"] < 0).mean()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- extras
def plot_oat_distribution(episodes: pd.DataFrame, out_path: str) -> str:
    """Histogram of segment mean outside temperature, marking the bins used in simulator validation."""
    t = clean_oat(episodes["mean_oat_c"]).dropna()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(t, bins=np.arange(np.floor(t.min()), np.ceil(t.max()) + 1, 1.0), color="#4c72b0", alpha=0.9)
    shares = []
    for edge in [0, 10, 20]:
        ax.axvline(edge, color="#c44e52", ls="--", lw=1)
    for lo, hi, name in [(-99, 0, "<0 °C"), (0, 10, "0–10"), (10, 20, "10–20"), (20, 99, ">20")]:
        shares.append(f"{name}: {100 * ((t >= lo) & (t < hi)).mean():.0f}%")
    ax.set_xlabel("Segment mean outside air temperature (°C)")
    ax.set_ylabel("Segments")
    ax.set_title("Outside temperature per segment — " + ", ".join(shares), loc="left", fontsize=10.5)
    ax.text(0.01, 0.95, f"{len(t):,} segments with valid OAT\nSimulator under-predicts energy\nby ~21% below 0 °C (handoff table)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#c44e52",
            bbox=dict(facecolor="white", edgecolor="#c44e52", alpha=0.9, pad=3))
    _style_axes(ax)
    return _savefig(fig, out_path)


def split_shift(episodes: pd.DataFrame,
                features=("mean_speed", "max_speed", "accel_std", "idle_frac", "stops_per_km",
                          "duration_s", "dist_km", "mean_oat_c")) -> pd.DataFrame:
    """Per-feature mean by split and two-sample KS statistic of val/test vs train (segments >= 0.5 km)."""
    from scipy.stats import ks_2samp
    ep = episodes[episodes["dist_km"] >= 0.5] if "dist_km" in episodes else episodes
    rows = []
    tr = ep[ep["split"] == "train"]
    for f in features:
        if f not in ep:
            continue
        row = {"feature": f}
        for sp in SPLIT_ORDER:
            row[f"mean_{sp}"] = round(float(ep.loc[ep["split"] == sp, f].mean()), 4)
        for sp in ["val", "test"]:
            other = ep.loc[ep["split"] == sp, f].dropna()
            if len(other) and len(tr):
                ks = ks_2samp(tr[f].dropna(), other)
                row[f"ks_{sp}_vs_train"] = round(float(ks.statistic), 4)
                row[f"ks_p_{sp}"] = float(ks.pvalue)
        rows.append(row)
    return pd.DataFrame(rows)


def data_quality(ts) -> pd.DataFrame:
    """Null/NaN share of every timeseries column (rows total), for the data-quality slide."""
    if _is_spark(ts):
        from pyspark.sql import functions as F
        from pyspark.sql.types import DoubleType, FloatType
        float_cols = {f.name for f in ts.schema.fields if isinstance(f.dataType, (DoubleType, FloatType))}
        exprs = []
        for c in ts.columns:
            cond = F.col(c).isNull()
            if c in float_cols:
                cond = cond | F.isnan(F.col(c))
            exprs.append(F.sum(F.when(cond, 1).otherwise(0)).alias(c))
        nulls = ts.agg(*exprs).toPandas().iloc[0]
        n = ts.count()
    else:
        nulls = ts.isna().sum()
        n = len(ts)
    return (pd.DataFrame({"column": nulls.index, "missing_rows": nulls.values.astype("int64")})
              .assign(missing_pct=lambda d: (100 * d["missing_rows"] / n).round(3), total_rows=n))


def episodes_by_split_type(episodes: pd.DataFrame) -> pd.DataFrame:
    """Segment counts by split x vehicle type (reproduces the handoff split table as a check)."""
    t = pd.crosstab(episodes["split"], episodes["veh_type"], margins=True, margins_name="Total")
    cols = [c for c in TYPE_ORDER if c in t.columns] + [c for c in t.columns if c not in TYPE_ORDER]
    rows = [r for r in SPLIT_ORDER + ["Total"] if r in t.index]
    return t.loc[rows, cols]


# --------------------------------------------------------------------------- reward weights from costs
def cost_to_reward_weights(electricity_usd_per_kwh: float, pack_usd_per_kwh: float,
                           pack_kwh: float = 15.0, nominal_v: float = 362.5,
                           efc_to_80pct: float = 1500.0) -> Dict[str, float]:
    """Dollar costs per Ah of |I| throughput and per Wh lost, and the implied weight ratio.

    Throughput convention: one equivalent full cycle (EFC) passes the capacity Q out and back in,
    i.e. 2*Q of |I|·dt, which is how summarize()/Ah-throughput counts both directions.
    """
    q_ah = pack_kwh * 1000.0 / nominal_v
    lifetime_ah = efc_to_80pct * 2.0 * q_ah
    usd_per_ah = pack_usd_per_kwh * pack_kwh / lifetime_ah
    usd_per_wh = electricity_usd_per_kwh / 1000.0
    return {"capacity_ah": q_ah, "lifetime_ah_throughput": lifetime_ah,
            "usd_per_ah": usd_per_ah, "usd_per_wh_lost": usd_per_wh,
            "wh_equivalent_per_ah": usd_per_ah / usd_per_wh}


def equivalent_w_stress(wh_equiv_per_ah: float, rms_current_a: float, ah_throughput: float,
                        duration_s: float) -> float:
    """w_stress so that sum(w_stress*(I/100)^2) equals the Ah-wear cost on a reference trip (w_loss=1 per Wh)."""
    stress_sum = (rms_current_a / 100.0) ** 2 * duration_s
    return wh_equiv_per_ah * ah_throughput / stress_sum


OAT_VALID_C = (-35.0, 45.0)  # outside the Ann Arbor climate range -> sensor sentinel/fault (VED logs -40 and up to 60)


def clean_oat(s: pd.Series) -> pd.Series:
    """Set outside-air-temperature readings outside OAT_VALID_C (e.g. the -40 °C sentinel) to NaN."""
    return s.where(s.between(*OAT_VALID_C))


def segment_features(ts: pd.DataFrame, stop_mps: float = 0.5) -> pd.DataFrame:
    """Rebuild episode-style features per (veh_id, trip, seg) from a pandas timeseries (cross-check for episodes)."""
    d = ts.sort_values(["veh_id", "trip", "seg", "t"], kind="stable")
    key = ["veh_id", "trip", "seg"]
    stopped = (d["speed_mps"] < stop_mps).to_numpy()
    first = np.r_[True, (d[key].to_numpy()[1:] != d[key].to_numpy()[:-1]).any(axis=1)]
    prev_stopped = np.r_[False, stopped[:-1]]
    new_stop = stopped & ~prev_stopped & ~first
    a = d["accel_mps2"]
    tmp = pd.DataFrame({k: d[k].to_numpy() for k in key})
    tmp["veh_type"] = d["veh_type"].astype(str).to_numpy()
    if "split" in d:
        tmp["split"] = d["split"].astype(str).to_numpy()
    tmp["v"] = d["speed_mps"].to_numpy()
    tmp["a"] = a.to_numpy()
    tmp["a_pos"] = a.where(a > 0).to_numpy()
    tmp["stopped"] = stopped
    tmp["new_stop"] = new_stop
    tmp["oat"] = clean_oat(d["oat_c"]).to_numpy() if "oat_c" in d else np.nan
    tmp["bat"] = d["hv_current_a"].notna().to_numpy() if "hv_current_a" in d else False
    agg = {"veh_type": ("veh_type", "first"), "duration_s": ("v", "size"), "dist_m": ("v", "sum"),
           "mean_speed": ("v", "mean"), "max_speed": ("v", "max"), "accel_std": ("a", "std"),
           "mean_pos_accel": ("a_pos", "mean"), "idle_frac": ("stopped", "mean"), "n_stops": ("new_stop", "sum"),
           "mean_oat_c": ("oat", "mean"), "has_battery_data": ("bat", "any")}
    if "split" in tmp:
        agg["split"] = ("split", "first")
    ep = tmp.groupby(key, sort=False).agg(**agg).reset_index()
    ep["dist_km"] = ep.pop("dist_m") / 1000.0
    ep["stops_per_km"] = ep["n_stops"] / ep["dist_km"].clip(lower=0.1)
    return ep


def sentinel_report(ts) -> pd.DataFrame:
    """Counts of suspicious values: OAT sentinels, PHEV/EV SOC == 0, accel_outlier flags, trip-id reuse."""
    if _is_spark(ts):
        from pyspark.sql import functions as F
        r = ts.agg(F.count(F.lit(1)).alias("rows"),
                   F.sum(F.when(F.col("oat_c").isNull() | F.isnan("oat_c"), 1).otherwise(0)).alias("oat_missing"),
                   F.sum(F.when(F.col("oat_c") <= -40, 1).otherwise(0)).alias("oat_eq_minus40"),
                   F.sum(F.when(F.col("oat_c") > OAT_VALID_C[1], 1).otherwise(0)).alias("oat_above_45"),
                   F.sum(F.when(F.col("hv_soc_pct") == 0, 1).otherwise(0)).alias("soc_eq_0"),
                   F.sum(F.col("accel_outlier").cast("int")).alias("accel_outlier_rows"),
                   F.countDistinct("trip").alias("distinct_trip_ids"),
                   F.countDistinct("veh_id", "trip").alias("distinct_vehicle_trips")).toPandas().iloc[0]
    else:
        o = ts["oat_c"]
        r = pd.Series({"rows": len(ts), "oat_missing": int(o.isna().sum()), "oat_eq_minus40": int((o <= -40).sum()),
                       "oat_above_45": int((o > OAT_VALID_C[1]).sum()),
                       "soc_eq_0": int((ts["hv_soc_pct"] == 0).sum()),
                       "accel_outlier_rows": int(ts["accel_outlier"].astype(bool).sum()),
                       "distinct_trip_ids": int(ts["trip"].nunique()),
                       "distinct_vehicle_trips": int(ts.groupby(["veh_id", "trip"]).ngroups)})
    return pd.DataFrame({"check": r.index, "value": [int(v) for v in r.values]})


def enrich_episodes(episodes: pd.DataFrame, project: str) -> pd.DataFrame:
    """Add split / veh_type to episodes from splits.csv / vehicles.csv if they are missing."""
    ep = episodes.copy()
    pq = os.path.join(project, "data", "parquet")
    if "veh_id" in ep:
        if "split" not in ep and os.path.exists(os.path.join(pq, "splits.csv")):
            sp = pd.read_csv(os.path.join(pq, "splits.csv"))
            ep = ep.merge(sp[["veh_id", _find_col(sp, ["split"])]].rename(
                columns={_find_col(sp, ["split"]): "split"}), on="veh_id", how="left")
        if "veh_type" not in ep and os.path.exists(os.path.join(pq, "vehicles.csv")):
            vh = pd.read_csv(os.path.join(pq, "vehicles.csv"))
            tcol = _find_col(vh, ["type"])
            ep = ep.merge(vh[["veh_id", tcol]].rename(columns={tcol: "veh_type"}), on="veh_id", how="left")
    return ep


# --------------------------------------------------------------------------- one-call runner
def run_all(spark, project: str, ts=None, episodes: Optional[pd.DataFrame] = None,
            ts_frac: float = 0.01, gps_frac: float = 0.005) -> Dict:
    """Build every Task 2 output under {project}/outputs/eda and return a summary dict."""
    out = os.path.join(project, "outputs", "eda")
    os.makedirs(out, exist_ok=True)
    if ts is None:
        ts = spark.read.parquet(os.path.join(project, "data", "parquet", "timeseries"))
    if episodes is None:
        episodes = pd.read_parquet(os.path.join(project, "data", "parquet", "episodes"))
    episodes = enrich_episodes(episodes, project)
    summary: Dict = {"n_episodes": int(len(episodes))}

    ret = load_retention(os.path.join(project, "outputs", "retention.csv"))
    summary["retention_warnings"] = check_retention(ret)
    plot_retention_funnel(ret, os.path.join(out, "retention_funnel.png"))

    by_type = load_retention_by_type(os.path.join(project, "outputs", "retention_by_type.csv"))
    cross = hours_miles_from_timeseries(ts)
    by_type["veh_type"] = by_type["veh_type"].astype(str)
    cross["veh_type"] = cross["veh_type"].astype(str)
    by_type = by_type.merge(cross, on="veh_type", how="left")
    by_type.to_csv(os.path.join(out, "hours_miles_by_type.csv"), index=False)
    plot_hours_miles_by_type(by_type, os.path.join(out, "hours_miles_by_type.png"))

    cols = ["veh_type", "split", "speed_mps", "accel_mps2", "accel_outlier"]
    samp = sample_timeseries(ts, ts_frac, cols)
    summary["distribution_sample_rows"] = int(len(samp))
    summary.update(plot_distributions(samp, episodes, os.path.join(out, "distributions.png"), ts_frac))
    plot_speed_accel_density(samp, os.path.join(out, "speed_accel_density.png"), ts_frac)

    gps = sample_timeseries(ts, gps_frac, ["lat", "lon", "speed_mps"])
    summary.update(plot_gps_map(gps, os.path.join(out, "gps_map.png"), frac=gps_frac))

    cov = battery_coverage(ts)
    cov.to_csv(os.path.join(out, "battery_coverage.csv"), index=False)
    battery_signal_stats(ts).to_csv(os.path.join(out, "battery_signal_stats.csv"), index=False)
    sentinel_report(ts).to_csv(os.path.join(out, "sentinel_report.csv"), index=False)

    plot_oat_distribution(episodes, os.path.join(out, "oat_distribution.png"))
    if "split" in episodes:
        split_shift(episodes).to_csv(os.path.join(out, "split_shift.csv"), index=False)
    data_quality(ts).to_csv(os.path.join(out, "data_quality.csv"), index=False)
    if {"split", "veh_type"} <= set(episodes.columns):
        episodes_by_split_type(episodes).to_csv(os.path.join(out, "segments_by_split_type.csv"))

    with open(os.path.join(out, "eda_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return summary
