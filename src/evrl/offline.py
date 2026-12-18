# Importing libraries
import numpy as np, pandas as pd
import evrl.sim.ev_sim as sim
import d3rlpy

# Column names used and saved per transition
OBS = ["soc_b", "soc_sc", "v", "a", "p_bus"]
OBS_COLS = [f"s_{k}" for k in OBS]
KEYS = ["veh_id", "trip", "seg", "policy", "step"]
A_MIN, A_MAX = -50.0, 90.0
SOC_BAND = (0.4, 0.8)

# Defining function to read one split (and chosen policies), sorted so each segment-policy run is one contiguous episode.
def load_transitions(path, split="train", policies=("good", "medium", "poor"), segments=None):
    df = pd.read_parquet(path, columns=KEYS + OBS_COLS + ["p_batt", "reward", "done"],
                         filters=[("split", "==", split), ("policy", "in", list(policies))])
    df["policy"] = df["policy"].astype(str)
    if segments is not None:
        df = df.merge(segments[["veh_id", "trip", "seg"]], on=["veh_id", "trip", "seg"])
    return df.sort_values(KEYS, ignore_index=True)

# Defining function to build dataset
def build_dataset(df):
    return d3rlpy.dataset.MDPDataset(
        observations=df[OBS_COLS].to_numpy(np.float32),
        actions=df[["p_batt"]].to_numpy(np.float32),
        rewards=df["reward"].to_numpy(np.float32),
        terminals=np.zeros(len(df), dtype=np.float32),
        timeouts=df["done"].to_numpy(np.float32))

# Defining function to compute observation mean and std
def obs_stats(df):
    x = df[OBS_COLS].to_numpy(np.float64)
    return x.mean(axis=0), x.std(axis=0)


# Defining function for making every algorithm standardize observations and map battery power
def make_algo(name, device, obs_mean=None, obs_std=None, batch_size=256, **overrides):
    scaler = (d3rlpy.preprocessing.StandardObservationScaler(mean=obs_mean, std=obs_std)
              if obs_mean is not None else d3rlpy.preprocessing.StandardObservationScaler())
    common = dict(
        batch_size=batch_size,
        observation_scaler=scaler,
        action_scaler=d3rlpy.preprocessing.MinMaxActionScaler(minimum=np.array([A_MIN]),
                                                              maximum=np.array([A_MAX])))

    defaults = {
        "bc": {},
        "td3bc": {"alpha": 2.5},
        "iql": {"expectile":0.7, "weight_temp":3.0},
        "cql": {},
    }
    config = {
        "bc": d3rlpy.algos.BCConfig,
        "td3bc": d3rlpy.algos.TD3PlusBCConfig,
        "iql": d3rlpy.algos.IQLConfig,
        "cql": d3rlpy.algos.CQLConfig,
    }[name]
    return config(**common, **{**defaults[name], **overrides}).create(device=device)

# Wrapping a trained model as a controller the simulator can use
class LearnedPolicy:
    def __init__(self, algo): self.algo = algo
    def reset(self): pass
    def __call__(self, obs):
        x = np.array([[obs[k] for k in OBS]], dtype=np.float32)
        return float(self.algo.predict(x)[0, 0])

# Evaluation
# Defining function to compute energy stored in the supercap at a given SOC (kWh)
def sc_energy_kwh(soc, P):
    return 0.5 * P["sc_c"] * sim.sc_voltage(soc, P) ** 2 / 3.6e6

# Defining function to pick a fixed random sample of test segments that have a driving style
def pick_eval_segments(clusters, n=1000, seed=0):
    pool = clusters[(clusters.split == "test") & (clusters.cluster >= 0)]
    return pool.sample(n=min(n, len(pool)), random_state=seed).reset_index(drop=True)

# Defining function to evaluate every controller on every segment from the same start
def evaluate(controllers, segments, P=None, soc_b0=0.80, soc_sc0=0.60):
    P = P or sim.make_params()
    env = sim.EVSupercapEnv(P)
    e0 = sc_energy_kwh(soc_sc0, P)
    rows = []
    for key, seg in segments.items():
        seg = seg.sort_values("t")
        for name, make in controllers.items():
            m = sim.summarize(sim.run_episode(env, make(), seg, soc_b=soc_b0, soc_sc=soc_sc0))
            d_e = sc_energy_kwh(m["final_soc_sc"], P) - e0
            rows.append({
                "veh_id": key[0], "trip": key[1], "seg": key[2], "controller": name, **m,
                "sc_delta_kwh": d_e,
                "loss_corrected_kwh": m["loss_kwh"] - d_e,
                "reward_corrected": m["total_reward"] + P["w_loss"] * d_e * 1000,
                "soc_in_band": SOC_BAND[0] <= m["final_soc_sc"] <= SOC_BAND[1]})
    return pd.DataFrame(rows)

# Defining function for mean per-segment difference vs the baseline, with a 95% bootstrap confidence interval
def paired_ci(results, metric, baseline="lowpass_filter", n_boot=2000, seed=0):
    wide = results.pivot_table(index=["veh_id", "trip", "seg"], columns="controller", values=metric)
    rng = np.random.default_rng(seed)
    out = {}
    for c in wide.columns.drop(baseline):
        d = (wide[c] - wide[baseline]).to_numpy()
        boots = rng.choice(d, (n_boot, len(d))).mean(axis=1)
        out[c] = {"mean_diff": d.mean(), "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}
    return pd.DataFrame(out).T

