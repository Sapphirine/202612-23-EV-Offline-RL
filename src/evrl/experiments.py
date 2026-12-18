# Experiments: A = data size, B = driving-style diversity, C = data quality

# Importing libraries
import hashlib, json, os, shutil, sys, time
import numpy as np
import pandas as pd
import d3rlpy
import evrl.sim.ev_sim as sim
import evrl.offline as off

# Experiment settings
ALGO, N_STEPS, SEEDS = "td3bc", 50_000, [0, 1, 2]
SIZE_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
STYLES = {"urban": "low speed, frequent idling",
          "suburban": "moderate speed, little idling",
          "highway": "high speed, few stops"}
STYLE_N = 2000
QUALITY_N = 5000
POLICIES = ["good", "medium", "poor"]

# Defining function to make configs for all three experiments
def make_configs():
    rows = []
    # Data Size
    for f in SIZE_FRACTIONS:
        for s in SEEDS:
            rows.append(dict(run_id=f"A_size_{round(f * 100):03d}pct_seed{s}", experiment="A_size",
                            fraction=f, style="all", policies="good+medium+poor", seed=s))
    # Driving style diversity
    for st in ["urban", "suburban", "highway", "mixed"]:
        for s in SEEDS:
            rows.append(dict(run_id=f"B_div_{st}_seed{s}", experiment="B_diversity",
                                 fraction=None, style=st, policies="good+medium+poor", seed=s))
    # Data quality
    for p in POLICIES:
        for s in SEEDS:
            rows.append(dict(run_id=f"C_qual_{p}_seed{s}", experiment="C_quality",
                                 fraction=None, style="all", policies=p, seed=s))


    return pd.DataFrame(rows)

# Defining function to compute one integer per segment for fast filtering
def seg_uid(df):
    return df["veh_id"].astype("int64") * 10_000_000 + df["trip"].astype("int64") * 100 + df["seg"].astype("int64")

# Defining function to make a short ID of a text
def fingerprint(text):
    return hashlib.md5(text.encode()).hexdigest()[:10]

# Defining function to load everything the runs share: train transitions, segment styles, eval segments, filter baseline
def prepare(project, device):
    t0 = time.time()
    # Copying the transition store to fast local disk
    local = "/content/work/transitions"
    if not os.path.exists(local):
        shutil.copytree(f"{project}/data/parquet/transitions", local)

    # Training transitions, all policies, sorted into contiguous episodes
    cols = off.KEYS + off.OBS_COLS + ["p_batt", "reward", "done"]
    train = pd.read_parquet(local, columns=cols, filters=[("split", "==", "train")])
    train["policy"] = train["policy"].astype(str).astype("category")
    train = train.sort_values(off.KEYS, ignore_index=True)
    train["seg_uid"] = seg_uid(train)

    # One observation scaler for every run
    obs_mean, obs_std = off.obs_stats(train)

    # Training segments with their driving style
    clusters = pd.read_parquet(f"{project}/data/parquet/episode_clusters")
    train_segs = clusters[clusters.split == "train"].copy()
    train_segs["seg_uid"] = seg_uid(train_segs)

    # The fixed 1000 evaluation segments and their 1 Hz driving
    eval_keys = pd.read_csv(f"{project}/outputs/eval_segments_test.csv")
    test_ts = pd.read_parquet(f"{project}/data/parquet/timeseries",
                              columns=["veh_id", "trip", "seg", "t", "speed_mps", "accel_mps2"],
                              filters=[("split", "==", "test")])
    test_ts = test_ts.merge(eval_keys[["veh_id", "trip", "seg"]], on=["veh_id", "trip", "seg"])
    eval_segments = {k: g for k, g in test_ts.groupby(["veh_id", "trip", "seg"])}

    # The filter's saved per-segment results on the same segments
    main = pd.read_csv(f"{project}/outputs/eval_main_test.csv")
    baseline = main[main.controller == "lowpass_filter"][["veh_id", "trip", "seg", "reward_corrected", "rms_I_A"]]

    # Defining fingerprints
    code = "".join(open(m.__file__).read() for m in (sim, off, sys.modules[__name__]))
    ctx = dict(project=project, device=device, train=train, train_segs=train_segs,
               obs_mean=obs_mean, obs_std=obs_std, eval_keys=eval_keys, eval_segments=eval_segments,
               baseline=baseline, code_fp=fingerprint(code),
               eval_fp=fingerprint(eval_keys[["veh_id", "trip", "seg"]].to_csv(index=False)))
    print(f"prepared in {(time.time() - t0) / 60:.1f} min | {len(train):,} train transitions | "
          f"{len(eval_segments)} eval segments | code {ctx['code_fp']} | eval {ctx['eval_fp']}")
    return ctx

# Choosing the training data for a run
# Defining function to pick the train segments for one config
def select_segments(cfg, train_segs):
    seed = int(cfg["seed"])
    if cfg["experiment"] == "A_size":
        if cfg["fraction"] >= 1.0:
            return train_segs
        # Sampling within each style
        return train_segs.groupby("cluster_name", group_keys=False).sample(frac=cfg["fraction"], random_state=seed)
    if cfg["experiment"] == "B_diversity":
        if cfg["style"] == "mixed":
            per = STYLE_N // 3
            parts = [train_segs[train_segs.cluster_name == name].sample(n=per + (i < STYLE_N % 3), random_state=seed)
                     for i, name in enumerate(STYLES.values())]
            return pd.concat(parts)
        return train_segs[train_segs.cluster_name == STYLES[cfg["style"]]].sample(n=STYLE_N, random_state=seed)
    # C_quality: a fixed size sample across all styles
    return train_segs[train_segs.cluster >= 0].sample(n=QUALITY_N, random_state=seed)

# Defining function to return transitions of the chosen segments and policies, still in contiguous episode order
def training_data(cfg, ctx):
    segs = select_segments(cfg, ctx["train_segs"])
    pols = cfg["policies"].split("+")
    train = ctx["train"]
    mask = train["seg_uid"].isin(set(segs["seg_uid"])) & train["policy"].isin(pols)
    return train[mask], len(segs)


# Defining function to train and evaluate on the fixed test segments for one run
def run_one(cfg, ctx, runner, test=False):
    out_dir = f"{ctx['project']}/outputs/results/{'runs_test' if test else 'runs'}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{cfg['run_id']}.json"
    n_steps = 2_000 if test else N_STEPS
    eval_segments = dict(list(ctx["eval_segments"].items())[:50]) if test else ctx["eval_segments"]

    # Training data and model
    df, n_segs = training_data(cfg, ctx)
    dataset = off.build_dataset(df)
    d3rlpy.seed(int(cfg["seed"]))
    algo = off.make_algo(ALGO, ctx["device"], obs_mean=ctx["obs_mean"], obs_std=ctx["obs_std"])
    t0 = time.time()
    algo.fit(dataset, n_steps=n_steps, n_steps_per_epoch=min(10_000, n_steps),
             logger_adapter=d3rlpy.logging.FileAdapterFactory(root_dir="/content/d3rlpy_logs"),
             experiment_name=cfg["run_id"], with_timestamp=False, show_progress=False, save_interval=10_000)
    train_min = (time.time() - t0) / 60

    # Closed loop evaluation
    t0 = time.time()
    res = off.evaluate({ALGO: lambda: off.LearnedPolicy(algo)}, eval_segments)
    eval_min = (time.time() - t0) / 60

    # Comparing with the filter on the same segments, overall, and per-driving style
    res = res.merge(ctx["eval_keys"][["veh_id", "trip", "seg", "cluster_name"]], on=["veh_id", "trip", "seg"])
    res = res.merge(ctx["baseline"], on=["veh_id", "trip", "seg"], suffixes=("", "_filter"))
    res["diff_reward"] = res["reward_corrected"] - res["reward_corrected_filter"]
    res["diff_rms"] = res["rms_I_A"] - res["rms_I_A_filter"]

    result = {
        **{k: (None if pd.isna(v) else v) for k, v in cfg.items()},
        "runner": runner, "test": test, "algo": ALGO, "n_steps": n_steps,
        "n_train_segments": int(n_segs), "n_train_transitions": int(len(df)),
        "train_minutes": round(train_min, 2), "eval_minutes": round(eval_min, 2),
        "code_fp": ctx["code_fp"], "eval_fp": ctx["eval_fp"], "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "overall": {m: float(res[m].mean()) for m in ["reward_corrected", "total_reward", "rms_I_A", "peak_I_A",
                                                      "ah_throughput", "loss_corrected_kwh", "sc_delta_kwh", "soc_in_band"]},
        "diff_vs_filter": {"reward": float(res.diff_reward.mean()), "rms": float(res.diff_rms.mean())},
        "by_style": {s: {"reward": float(g.reward_corrected.mean()), "diff_reward": float(g.diff_reward.mean())}
                     for s, g in res.groupby("cluster_name")},
        "per_segment": {"keys": res[["veh_id", "trip", "seg"]].values.tolist(),
                        "diff_reward": res.diff_reward.round(4).tolist()},
    }

    # Writing atomically
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(result, fh, default=lambda o: o.item())
    os.replace(tmp, path)
    print(f"{cfg['run_id']}: {n_segs:,} segments, {len(df):,} transitions | train {train_min:.1f} min, "
          f"eval {eval_min:.1f} min | diff vs filter {result['diff_vs_filter']['reward']:+.2f}")
    return result

# Running a whole experiment, checking progress, combining results
def run_experiment(experiment, ctx, runner):
    cfgs = make_configs()
    cfgs = cfgs[cfgs.experiment == experiment]
    todo = [c for c in cfgs.to_dict("records")
            if not os.path.exists(f"{ctx['project']}/outputs/results/runs/{c['run_id']}.json")]
    print(f"{experiment}: {len(cfgs) - len(todo)} done, {len(todo)} to run")
    for cfg in todo:
        run_one(cfg, ctx, runner)


# Defining function to give status of experiments
def status(project):
    cfgs = make_configs()
    cfgs["done"] = [os.path.exists(f"{project}/outputs/results/runs/{r}.json") for r in cfgs.run_id]
    return cfgs.groupby("experiment").done.agg(done="sum", total="count")

# Defining function to load results
def load_results(project):
    folder = f"{project}/outputs/results/runs"
    runs = [json.load(open(f"{folder}/{f}")) for f in sorted(os.listdir(folder)) if f.endswith(".json")]
    df = pd.json_normalize(runs, sep=".")
    for col in ["code_fp", "eval_fp"]:
        if df[col].nunique() > 1:
            print(f"WARNING: runs used different {col}: {df[col].value_counts().to_dict()}")
    return df