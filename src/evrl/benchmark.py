"""Measure VED trip resampling and segment simulation on local Spark workers."""

import hashlib
import os
import platform
from pathlib import Path
from time import perf_counter

import pandas as pd


SEED = 42
FRACTIONS = {"etl": (0.10, 0.25, 0.50, 1.0), "simulation": (0.025, 0.05, 0.10, 0.20)}
FIXED = {"etl": 0.25, "simulation": 0.05}
INPUTS = {"etl": "ved_clean", "simulation": "timeseries"}
KEYS = {"etl": ["veh_id", "trip"], "simulation": ["veh_id", "trip", "seg"]}
LABELS = {"etl": "ETL resampling", "simulation": "Simulation"}
RESULT_COLUMNS = ["stage", "fraction", "workers", "repeat", "input_rows", "seconds", "rows_per_s"]
SUMMARY_SCHEMA = (
    "veh_id int, trip int, seg int, peak_I_A double, rms_I_A double, "
    "ah_throughput double, loss_kwh double, final_soc_sc double, unmet_s long, "
    "dumped_kwh double, total_reward double"
)


def runtime_cores():
    """Report the CPU capacity available to this process, including Linux quotas."""
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "cpu.max").is_file():
        quota, period = (cgroup / "cpu.max").read_text().split()
        if quota != "max":
            available = min(available, int(quota) / int(period))
    elif (cgroup / "cpu/cpu.cfs_quota_us").is_file():
        quota = int((cgroup / "cpu/cpu.cfs_quota_us").read_text())
        period = int((cgroup / "cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            available = min(available, quota / period)
    return available


def simulate_segment(segment):
    """Run the low-pass controller in time order and return one simulator summary."""
    from evrl.sim import ev_sim as sim

    segment = segment.sort_values("t")
    trace = sim.run_episode(sim.EVSupercapEnv(sim.make_params()), sim.LowPassFilter(), segment)
    identifiers = {key: int(segment[key].iat[0]) for key in KEYS["simulation"]}
    return pd.DataFrame([{**identifiers, **sim.summarize(trace)}])


def workload(rows, stage):
    """Build the grouped Spark computation for one pipeline stage."""
    if stage == "etl":
        from evrl.etl import SCHEMA, resample_trip

        return rows.groupBy(*KEYS[stage]).applyInPandas(resample_trip, schema=SCHEMA)
    return rows.groupBy(*KEYS[stage]).applyInPandas(simulate_segment, schema=SUMMARY_SCHEMA)


def sample_groups(rows, keys, ranked_ids, group_count, fraction):
    """Select the first rounded fraction of seeded group IDs and keep all their rows."""
    from pyspark.sql import functions as F

    if fraction == 1.0:
        return rows
    take = max(1, int(group_count * fraction + 0.5))
    selected = ranked_ids.limit(take)
    return rows.join(F.broadcast(selected), keys, "left_semi")


def start_workers(workers):
    """Start a fresh local session with fixed partitioning at both worker counts."""
    from pyspark.sql import SparkSession

    session = (SparkSession.builder.master(f"local[{workers}]")
               .appName("ved_scalability")
               .config("spark.driver.memory", "8g")
               .config("spark.sql.shuffle.partitions", "16")
               .config("spark.sql.files.minPartitionNum", "16")
               .config("spark.sql.adaptive.enabled", "false")
               .config("spark.executorEnv.PYTHONPATH", os.environ["PYTHONPATH"])
               .getOrCreate())
    if session.sparkContext.master != f"local[{workers}]":
        raise RuntimeError(f"Unexpected Spark master: {session.sparkContext.master}")
    return session


def checkpoint_path(project, work_dir):
    """Identify partial runs from the same machine, software, code and input files."""
    import numpy as np
    import pyarrow
    import pyspark

    identity = hashlib.sha256()
    environment = (platform.node(), platform.python_version(), runtime_cores(), pyspark.__version__,
                   pd.__version__, np.__version__, pyarrow.__version__)
    identity.update(repr(environment).encode())
    for name in ("benchmark.py", "etl.py", "sim/ev_sim.py"):
        identity.update((project / "src/evrl" / name).read_bytes())
    for directory in INPUTS.values():
        folder = project / "data/parquet" / directory
        files = sorted(folder.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet files in {folder}")
        for file in files:
            stat = file.stat()
            identity.update(repr((str(file), stat.st_size, stat.st_mtime_ns)).encode())
    return Path(work_dir) / f"scalability_{identity.hexdigest()[:20]}.csv"


def save_csv(frame, destination):
    """Replace a small CSV only after the complete new file has been written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(destination)


def measure_stage(spark, project, stage, workers, records, checkpoint):
    """Prepare nested whole-group inputs and time three full computations per size."""
    from pyspark import StorageLevel
    from pyspark.sql import functions as F

    fractions = FRACTIONS[stage] if workers == 2 else (FIXED[stage],)
    completed = {(r["stage"], r["workers"], r["fraction"], r["repeat"]) for r in records}
    keys = KEYS[stage]
    source = spark.read.parquet(str(project / "data/parquet" / INPUTS[stage]))
    ids = source.select(*keys).distinct().persist()
    try:
        group_count = ids.count()
        if not group_count:
            raise ValueError(f"Empty {stage} input")
        ranked = ids.orderBy(F.xxhash64(F.lit(SEED), *keys), *keys)
        for fraction in fractions:
            repeats = [n for n in (1, 2, 3) if (stage, workers, fraction, n) not in completed]
            if not repeats:
                continue
            selected = sample_groups(source, keys, ranked, group_count, fraction)
            selected.persist(StorageLevel.DISK_ONLY)
            try:
                input_rows = selected.count()
                for repeat in repeats:
                    job = workload(selected, stage)
                    start = perf_counter()
                    job.write.format("noop").mode("overwrite").save()
                    seconds = perf_counter() - start
                    records.append(dict(stage=stage, fraction=fraction, workers=workers,
                                        repeat=repeat, input_rows=input_rows, seconds=seconds,
                                        rows_per_s=input_rows / seconds))
                    save_csv(pd.DataFrame(records, columns=RESULT_COLUMNS), checkpoint)
                    print(f"{stage:10} {fraction:6.1%}  local[{workers}]  run {repeat}/3  "
                          f"{input_rows:,} rows  {seconds:.2f} s  {input_rows / seconds:,.0f} rows/s",
                          flush=True)
            finally:
                selected.unpersist(blocking=True)
    finally:
        ids.unpersist(blocking=True)


def validate_results(results):
    """Check all 30 runs, their rates, and equal sample sizes across worker counts."""
    import numpy as np

    expected = {(stage, f, w, repeat) for stage in FRACTIONS for w in (1, 2)
                for f in (FRACTIONS[stage] if w == 2 else (FIXED[stage],))
                for repeat in (1, 2, 3)}
    key = ["stage", "fraction", "workers", "repeat"]
    actual = set(results[key].itertuples(index=False, name=None))
    if actual != expected or len(results) != len(expected):
        raise ValueError("The benchmark requires three repeats of each of ten configurations.")
    measurements = results[["input_rows", "seconds", "rows_per_s"]].to_numpy()
    if not np.isfinite(measurements).all() or (measurements <= 0).any():
        raise ValueError("All measurements must be finite and positive.")
    if not np.allclose(results.rows_per_s, results.input_rows / results.seconds):
        raise ValueError("Recorded throughput does not match input rows divided by time.")
    if (results.groupby(["stage", "fraction"]).input_rows.nunique() != 1).any():
        raise ValueError("Input size changed between repeats or worker counts.")


def run_benchmark(project, initial_session, work_dir="/content/work"):
    """Time both stages and publish the raw measurements after all checks pass."""
    project = Path(project)
    checkpoint = checkpoint_path(project, work_dir)
    records = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
    initial_session.stop()
    for workers in (1, 2):
        spark = start_workers(workers)
        try:
            for stage in FRACTIONS:
                measure_stage(spark, project, stage, workers, records, checkpoint)
        finally:
            spark.stop()
    results = pd.DataFrame(records, columns=RESULT_COLUMNS).sort_values(
        ["stage", "fraction", "workers", "repeat"]).reset_index(drop=True)
    validate_results(results)
    save_csv(results, project / "outputs/scalability/results.csv")
    checkpoint.unlink(missing_ok=True)
    return results


def medians(results):
    """Summarize the three observations at each stage, fraction and worker count."""
    validate_results(results)
    return (results.groupby(["stage", "fraction", "workers"], as_index=False)
            .agg(input_rows=("input_rows", "first"), seconds=("seconds", "median"),
                 rows_per_s=("rows_per_s", "median")))


def draw_scaling(summary, output_dir, cores):
    """Save the data-size and worker-count figures with runtime and throughput panels."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = {"etl": "#156083", "simulation": "#ab481d"}
    metrics = [("seconds", "Median runtime (s)"), ("rows_per_s", "Median throughput (input rows/s)")]
    for view in ("data", "worker"):
        data_view = view == "data"
        title = ("More input at two workers" if data_view else
                 "More workers at fixed input")
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5))
        fig.suptitle(title, fontsize=16, fontweight="bold", x=0.09, ha="left")
        caption = (f"{cores:g} CPU cores available   ·   3 runs per point   ·   "
                   + ("Whole trips for ETL, whole segments for simulation" if data_view
                      else "25% of trips for ETL, 5% of segments for simulation"))
        fig.text(0.09, 0.88, caption, fontsize=9, color="#454c50")
        for stage, name in LABELS.items():
            sub = summary[summary.stage == stage]
            sub = sub[sub.workers == 2] if data_view else sub[sub.fraction == FIXED[stage]]
            x = sub.fraction * 100 if data_view else sub.workers
            for axis, (metric, ylabel) in zip(axes, metrics):
                axis.plot(x, sub[metric], color=palette[stage], label=name, marker="o", linewidth=2)
                axis.set_ylabel(ylabel)
                axis.set_xlabel("Input groups sampled (%)" if data_view else "Local Spark workers")
                axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                axis.grid(axis="y", alpha=0.25)
                axis.spines[["right", "top"]].set_visible(False)
                if data_view:
                    axis.set_xscale("log")
                    ticks = [2.5, 5, 10, 20, 25, 50, 100]
                    axis.set_xticks(ticks, [str(t) for t in ticks])
                    axis.minorticks_off()
                else:
                    axis.set_xticks([1, 2])
        for axis in axes:
            largest = max(max(line.get_ydata()) for line in axis.lines)
            axis.set_ylim(0, largest * 1.1)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.77, wspace=0.36)
        fig.savefig(output_dir / f"{view}_scaling.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def findings(summary):
    """Describe per-row bottlenecks and observed speedups from the measured medians."""
    largest = (summary[summary.workers == 2].sort_values("fraction")
               .groupby("stage").tail(1).sort_values("rows_per_s"))
    slow, fast = list(largest.itertuples(index=False))
    first = (f"At each stage's largest two-worker input, {LABELS[slow.stage].lower()} was the "
             f"per-row bottleneck at {slow.rows_per_s:,.0f} input rows/s, compared with "
             f"{fast.rows_per_s:,.0f} for {LABELS[fast.stage].lower()}.")
    changes = []
    for stage, fraction in FIXED.items():
        sub = summary[(summary.stage == stage) & (summary.fraction == fraction)].set_index("workers")
        one, two = sub.at[1, "seconds"], sub.at[2, "seconds"]
        direction = "reduced" if two < one else ("increased" if two > one else "preserved")
        changes.append(f"{direction} {LABELS[stage]} time from {one:.2f} to {two:.2f} s "
                       f"({one / two:.2f}× speedup)")
    return first + " On the fixed inputs, doubling workers " + " and ".join(changes) + "."
