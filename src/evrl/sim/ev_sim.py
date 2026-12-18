import numpy as np
import pandas as pd

# Creating simulator parameters
DEFAULTS = dict(
    # Vehicle
    mass_kg=1600.0, sc_mass_kg=30.0,
    rot_factor=1.05,
    cd_a=0.66, c_rr=0.010, rho=1.2, g=9.81,
    eta_trac=0.90, eta_regen=0.80,
    motor_max_kw=80.0, regen_max_kw=50.0,
    regen_min_speed=2.0,
    aux_kw=0.5,

    # Battery
    batt_kwh=15.0, batt_v_nom=360.0,
    voc_min=330.0, voc_max=395.0,
    r_int=0.10,
    batt_dis_max_kw=90.0, batt_ch_max_kw=50.0,
    soc_min=0.05, soc_max=0.95,

    # Supercapacitor pack
    sc_c=20.0, sc_vmax=300.0, sc_vmin_frac=0.5,
    sc_esr=0.05, sc_eta=0.95,
    sc_p_max_kw=60.0,

    # Reward weights
    w_loss=1.0,
    w_stress=6.4, i_ref=100.0,
    w_soc=5.0, soc_sc_target=0.6,
    w_unmet=10.0,
)


def make_params(**overrides):
    P = {**DEFAULTS, **overrides}
    # Computing derived quantities used below
    P["batt_q_ah"] = P["batt_kwh"] * 1000 / P["batt_v_nom"]
    P["sc_vmin"] = P["sc_vmax"] * P["sc_vmin_frac"]
    P["sc_emax"] = 0.5 * P["sc_c"] * P["sc_vmax"] ** 2
    P["sc_emin"] = 0.5 * P["sc_c"] * P["sc_vmin"] ** 2
    return P

# Computing Power demand
# Defining function to compute power needed at the wheels (kW)
def wheel_power_kw(v, a, grade, P):
    m = P["mass_kg"] + P["sc_mass_kg"]
    theta = np.arctan(grade)
    f_inertia = m * P["rot_factor"] * a
    f_aero = 0.5 * P["rho"] * P["cd_a"] * v ** 2
    f_roll = m * P["g"] * P["c_rr"] * np.cos(theta) * (v > 0.1)
    f_grade = m * P["g"] * np.sin(theta)
    return (f_inertia + f_aero + f_roll + f_grade) * v / 1000

# Defining function to convert wheel power to the power the electrical bus must supply
def bus_demand_kw(p_wheel, v, P):
    if p_wheel >= 0:
      p_trac = min(p_wheel, P["motor_max_kw"])
      return p_trac / P["eta_trac"] + P["aux_kw"], p_wheel - p_trac
    # Braking
    p_regen = max(p_wheel, -P["regen_max_kw"]) if v >= P["regen_min_speed"] else 0.0
    return p_regen * P["eta_regen"] + P["aux_kw"], 0.0

# Battery model
# Defining function to compute open-circuit voltage rises linearly with SOC
def batt_voc(soc, P):
    return P["voc_min"] + (P["voc_max"] - P["voc_min"]) * soc

# Defining function for battery delivery p_kw to the bus
def batt_step(p_kw, soc, P, dt=1.0):
    voc, R, p = batt_voc(soc, P), P["r_int"], p_kw * 1000
    disc = max(voc ** 2 - 4 * R * p, 0.0)
    I = (voc - np.sqrt(disc)) / (2 * R)
    soc_new = soc - I * dt / (3600 * P["batt_q_ah"])
    return soc_new, I, I ** 2 * R / 1000

# Defining battery limtis
def batt_limits_kw(soc, P):
    p_dis = P["batt_dis_max_kw"] if soc > P["soc_min"] else 0.0
    p_ch = P["batt_ch_max_kw"] if soc < P["soc_max"] else 0.0
    return -p_ch, p_dis

# Supercapacitor model
def sc_voltage(soc, P):
    return P["sc_vmin"] + soc * (P["sc_vmax"] - P["sc_vmin"])

def sc_soc(V, P):
    return (V - P["sc_vmin"]) / (P["sc_vmax"] - P["sc_vmin"])

def sc_step(p_kw, soc, P, dt=1.0):
    V, p = sc_voltage(soc, P), p_kw * 1000
    p_term = p / P["sc_eta"] if p >= 0 else p * P["sc_eta"]
    I = p_term / V
    esr_loss = I ** 2 * P["sc_esr"]
    E_new = 0.5 * P["sc_c"] * V ** 2 - (p_term + esr_loss) * dt
    E_new = np.clip(E_new, P["sc_emin"], P["sc_emax"])
    soc_new = sc_soc(np.sqrt(2 * E_new / P["sc_c"]), P)
    return soc_new, I, (abs(p - p_term) + esr_loss) / 1000

def sc_limits_kw(soc, P, dt=1.0):
    E = 0.5  * P["sc_c"] * sc_voltage(soc, P) ** 2
    p_dis = min(P["sc_p_max_kw"], P["sc_eta"] * (E - P["sc_emin"])/ dt / 1000)
    p_ch = min(P["sc_p_max_kw"], (P["sc_emax"] - E) / dt / P["sc_eta"] / 1000)
    return -p_ch, p_dis

# Running a controller through a segment
OBS_KEYS = ["soc_b", "soc_sc", "v", "a", "grade", "p_bus"]

# Defining class for one real driving segment replayed second by second
class EVSupercapEnv:
    def __init__(self, P):
        self.P = P
    # Defining function for real driving inputs for this segment
    def reset(self, seg, soc_b=0.80, soc_sc=0.60, aux_kw=None):
        self.v = seg.speed_mps.to_numpy()
        self.a = seg.accel_mps2.to_numpy()
        self.grade = seg["grade"].to_numpy() if "grade" in seg else np.zeros(len(self.v))
        aux = np.full(len(self.v), self.P["aux_kw"]) if aux_kw is None else np.asarray(aux_kw)

        # Precomputing bus demand for every second
        self.p_bus = np.zeros(len(self.v)); self.unmet_trac = np.zeros(len(self.v))
        for k in range(len(self.v)):
            pw = wheel_power_kw(self.v[k], self.a[k], self.grade[k], self.P)
            pb, un = bus_demand_kw(pw, self.v[k], self.P)
            self.p_bus[k] = pb - self.P["aux_kw"] + aux[k]
            self.unmet_trac[k] = un 
        
        self.k, self.soc_b, self.soc_sc = 0, soc_b, soc_sc
        return self.obs()

    # Defining function to show what the controller sees this second
    def obs(self):
        k = self.k
        return dict(soc_b=self.soc_b, soc_sc=self.soc_sc, v=self.v[k], a=self.a[k],
                    grade=self.grade[k], p_bus=self.p_bus[k])
        
    def step(self, action_kw):
        P, k = self.P, self.k
        p_bus = self.p_bus[k]

        # Defining feasible battery power
        b_lo, b_hi = batt_limits_kw(self.soc_b, P)
        s_lo, s_hi = sc_limits_kw(self.soc_sc, P)
        lo, hi = max(b_lo, p_bus - s_hi), min(b_hi, p_bus - s_lo)

        # Clipping the request into the feasible range
        unmet, dumped = self.unmet_trac[k], 0.0
        if lo <= hi:
            p_b = float(np.clip(action_kw, lo, hi)); p_sc = p_bus - p_b
        elif p_bus > 0:
            p_b, p_sc = b_hi, s_hi
            unmet += p_bus - (b_hi + s_hi)
        else:
            p_b, p_sc = b_lo, s_lo
            dumped = (b_lo + s_lo) - p_bus

        # Applying to both storage models
        self.soc_b, i_b, loss_b = batt_step(p_b, self.soc_b, P)
        self.soc_sc, i_sc, loss_sc = sc_step(p_sc, self.soc_sc, P)

        # Computing reward
        loss_kw = loss_b + loss_sc
        reward = -(P["w_loss"] * loss_kw / 3.6
                   + P["w_stress"] * (i_b / P["i_ref"]) ** 2
                   + P["w_soc"] * (self.soc_sc - P["soc_sc_target"]) ** 2
                   + P["w_unmet"] * unmet)
        
        # Advancing one second
        self.k += 1
        done = self.k >= len(self.v) - 1
        info = dict(p_batt=p_b, p_sc=p_sc, i_batt=i_b, i_sc=i_sc, loss_kw=loss_kw,
                    unmet_kw=unmet, dumped_kw=dumped, proj_kw=abs(p_b - action_kw))
        return self.obs(), reward, done, info

# Controllers
# Defining class for a normal EV where battery supplies everything and supercap stays idle
class BatteryOnly:
    def reset(self): pass
    def __call__(self, obs): return obs["p_bus"]

# Defining class for Low pass filter. Battery follows a smoothed version of demand, supercap
# covers the fast part, and a recovery term pushes the supercap back toward its target SOC
class LowPassFilter:
    def __init__(self, tau_s=20.0, k_soc=20.0, target=0.6):
        self.tau, self.k_soc, self.target = tau_s, k_soc, target
    def reset(self): self.p_f = None
    def __call__(self, obs):
        p = obs["p_bus"]
        self.p_f = p if self.p_f is None else self.p_f + (p - self.p_f) / self.tau
        return self.p_f + self.k_soc * (self.target - obs["soc_sc"])

# Defining class for adding gaussian noise to any controller
class Noisy:
    def __init__(self, base, sigma_kw, seed=0):
        self.base, self.sigma, self.rng = base, sigma_kw, np.random.default_rng(seed)
    def reset(self): self.base.reset()
    def __call__(self, obs): return self.base(obs) + self.rng.normal(0, self.sigma)

# Defining function to run one row per second: state, action, reward, next state, done, plus physical details
def run_episode(env, controller, seg, **reset_kw):
    obs = env.reset(seg, **reset_kw)
    controller.reset()
    rows, done = [], False
    while not done:
        action = controller(obs)
        nxt, r, done, info = env.step(action)
        rows.append({**{f"s_{k}": obs[k] for k in OBS_KEYS}, "action": action, "reward": r,
                     **{f"s2_{k}": nxt[k] for k in OBS_KEYS}, "done": done, **info})
        obs = nxt
    return pd.DataFrame(rows)

# Defining function to summarize evaluation metrics for one episode
def summarize(tr):
    i = tr.i_batt
    return dict(
        peak_I_A=i.abs().max(), rms_I_A=np.sqrt((i ** 2).mean()),
        ah_throughput=i.abs().sum() / 3600,
        loss_kwh=tr.loss_kw.sum() / 3600,
        final_soc_sc=tr.s2_soc_sc.iloc[-1],
        unmet_s=int((tr.unmet_kw > 0.01).sum()),
        dumped_kwh=tr.dumped_kw.sum() / 3600,
        total_reward=tr.reward.sum(),
    )