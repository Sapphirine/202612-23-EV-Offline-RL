# What Data Does Offline RL Need for EV Energy Management?

**Offline reinforcement learning for battery–supercapacitor power splitting, trained on 37.2M transitions built from real-world driving.**

EECS E6893 Big Data Analytics · Columbia University · Fall 2026 · Group 23

Authors: Alex Lynch, Ala Al-Shargabi, Sam Nawaly Abdella 

**Links:**

- Slides: https://docs.google.com/presentation/d/1pYLpp-1PPtxK5gmNXXyqOeFIOoUlhNW4/edit?usp=sharing&ouid=110464894568152717930&rtpof=true&sd=true 
- YouTube: https://...
- Report: https://...
---

## Table of contents

1. [Overview](#overview)
2. [Key results](#key-results)
3. [System architecture](#system-architecture)
4. [Data](#data)
5. [Repository structure](#repository-structure)
6. [Setup](#setup)
7. [Running the pipeline](#running-the-pipeline)
8. [Notebook guide](#notebook-guide)
9. [Reproducing the main results](#reproducing-the-main-results)
10. [Kafka streaming demo](#kafka-streaming-demo)
11. [Known issues and tips](#known-issues-and-tips)
12. [Limitations](#limitations)
13. [Future work](#future-work)
14. [Acknowledgements](#acknowledgements)
15. [References](#references)

---

## Overview

Hard acceleration and braking pull current spikes from an electric vehicle's battery, which speeds up its degradation. A **supercapacitor** can absorb those spikes, but a controller has to decide, every second, how much power comes from the battery and how much from the supercapacitor.

We train that controller with **offline reinforcement learning**, which learns only from logged data, so no trial and error on real vehicles is needed. Our research question is a data question:

> **How do the volume, diversity and quality of driving data affect offline RL policy performance?**

To answer it, we built an end-to-end pipeline:

- a **Spark ETL** that turns the public Vehicle Energy Dataset (VED) into 15.1M clean, one-second driving rows;
- a **battery + supercapacitor simulator**, validated against real EV logs, that replays those drives under three behavior policies to generate **37.2M RL transitions**;
- **offline RL training and evaluation** (BC, TD3+BC, IQL, CQL with d3rlpy) against rule-based baselines;
- **39 controlled experiments** on data volume, driving-style diversity and data quality;
- a **Kafka streaming deployment** that runs the learned policy on a live replay of a real drive.

The driving profiles are real; the storage system's behavior (actions, rewards, charge levels) is simulated.

## Key results

All results are on **1,000 test segments from vehicles never seen in training**, with a supercapacitor energy correction so that no controller can win by draining its storage.

| Finding | Result |
| --- | --- |
| **Main result** | TD3+BC beats a tuned low-pass filter by **+5.7% reward** (3/3 seeds positive) with **5.5% lower RMS battery current** |
| **Volume** | 1% of the training data (0.3M transitions) performed as well as 100% (30M); more data only reduced run-to-run variance |
| **Diversity** | Urban or suburban training data: **+8%**; highway-only data: **−14%** (never sees stop-and-go driving) |
| **Quality** | TD3+BC on clean, deterministic filter data alone **failed (−190%)**, while behavior cloning on the same data matched the filter; noisy data worked |
| **Streaming** | Policy served on Kafka at **~38 ms per message**, reproducing the offline score for the demo drive |

**Takeaway:** for offline RL in this setting, *what is in the data matters more than how much*.

| Experiment A: volume | Experiment B: diversity | Experiment C: quality |
| --- | --- | --- |
| ![Volume](outputs/results/figures/A_size.png) | ![Diversity](outputs/results/figures/B_diversity.png) | ![Quality](outputs/results/figures/C_quality.png) |

## System architecture

```mermaid
flowchart LR
    A[VED raw logs<br/>384 vehicles] --> B[Spark ETL<br/>clean · 1 Hz · segments<br/>15.1M rows]
    B --> C[Split by vehicle<br/>+ k-means driving styles]
    C --> D[EV + supercap simulator<br/>validated on real EVs]
    D --> E[Spark generation<br/>3 behavior policies]
    E --> F[(Transition store<br/>Parquet · 37.2M rows · 2.7 GB)]
    F --> G[Offline RL<br/>BC · TD3+BC · IQL · CQL]
    G --> H[Evaluation<br/>1,000 unseen test segments]
    H --> I[Experiments A/B/C<br/>39 runs]
    G --> J[Kafka streaming demo<br/>producer → 2 simulators → live plot]
```

**Control problem (MDP):**

| | |
| --- | --- |
| **State** | battery SOC, supercapacitor SOC, speed, acceleration, bus power demand |
| **Action** | battery power in kW, bounded to [−50, 90]; the supercapacitor supplies the rest |
| **Reward** | −(energy losses in Wh + 6.4·(I/100 A)² + 5·(SOC_sc − 0.6)² + 10·unmet kW), per second |
| **Episode** | one continuous driving segment |

The battery-stress weight (6.4) was calibrated from dollar costs of energy and battery wear (range 2.5–10.2).

## Data

### Source

**Vehicle Energy Dataset (VED)**, Oh et al., recorded in Ann Arbor, Michigan: <https://github.com/gsoh/VED>

- 384 vehicles: 264 ICE, 93 HEV, 24 PHEV, 3 EV
- About 104.5k miles in the public release (the original paper reports 374k)
- OBD-II and GPS signals: speed, location, and for electrified vehicles, battery voltage, current and state of charge

### Processing

| Stage | Output |
| --- | --- |
| ETL (`02_etl_dev`) | 15,115,054 one-second rows, 35,567 segments, 97.5k miles kept |
| Split | train / validation / test **by vehicle** (`data/parquet/splits.csv`) |
| Driving styles (`05_clustering`) | k-means on train segments: urban, suburban, highway |
| Transitions (`09_generate_dataset`) | 37,173,954 rows (2.7 GB Parquet), 30.3M for training |

Behavior policies used to generate the data:

| Policy | Definition | Avg. reward per step |
| --- | --- | --- |
| good | low-pass filter (τ = 20 s, SOC recovery) | −0.44 |
| medium | filter + 5 kW Gaussian noise | −0.60 |
| poor | battery-only + 15 kW Gaussian noise | −2.37 |

### Data quirks handled in the ETL

- Battery discharge is logged as **negative current**, so battery power = −V·I.
- Battery signals update only about every **5 s** (sample-and-hold); we interpolate only across gaps of 10 s or less.
- **−40 °C** outside temperature means "no reading".
- PHEV battery SOC reads exactly 0 in about 24% of battery seconds.
- **Trip IDs repeat across vehicles**, so every join keys on (vehicle, trip).

### What's in this repository

The `data/` folder is **not included** (raw archives, Parquet and transitions total several GB), except `data/parquet/splits.csv` and `data/parquet/vehicles.csv`, which record the exact train/validation/test vehicle split. Everything else is regenerated by the notebooks.

## Repository structure

```
.
├── README.md
├── data/
│   └── parquet/
│       ├── splits.csv              # vehicle → train / val / test
│       └── vehicles.csv            # vehicle metadata (type, specs)
├── notebooks/                      # run in order, see "Notebook guide"
│   ├── 01_explore_data.ipynb
│   ├── ...
│   └── 14_kafka_demo.ipynb
├── outputs/
│   ├── models/                     # trained policies: {bc,td3bc,iql,cql}_seed0.d3 + training histories
│   ├── results/
│   │   ├── runs/                   # one JSON per experiment run (39 runs)
│   │   ├── figures/                # A_size.png, B_diversity.png, C_quality.png
│   │   ├── summary.csv             # experiment summary with CIs
│   │   └── control_bc_good.csv     # BC control for Experiment C
│   ├── clustering/                 # driving-style clusters, k selection
│   ├── eda/                        # exploratory figures and stats
│   ├── scalability/                # data and worker scaling benchmarks
│   ├── eval_main_*.csv             # main algorithm comparison
│   ├── reward_*.csv                # reward calibration
│   ├── retention*.csv              # ETL retention per step
│   ├── transitions_summary.csv     # generated dataset summary
│   ├── sim_validation.png          # simulator vs real EV logs
│   ├── kafka_demo_log.csv          # streamed demo run, per second
│   └── kafka_demo_backup.mp4       # replay video of the demo
└── src/
    └── evrl/
        ├── etl.py                  # Spark ETL: extract, clean, resample, segment, split
        ├── sim/ev_sim.py           # vehicle, battery and supercap models; env; controllers
        ├── offline.py              # dataset building, algorithms, evaluation, bootstrap CIs
        ├── experiments.py          # Experiments A/B/C: configs, runner, result loading
        ├── clustering.py           # driving-style features and k-means
        ├── benchmark.py            # scalability benchmarks
        └── eda.py                  # exploratory analysis helpers
```

## Setup

The project runs entirely in **Google Colab** with files on **Google Drive**.

1. **Clone or copy** this repository into your Drive as `MyDrive/ev_offline_rl/`.
2. **Download VED** from <https://github.com/gsoh/VED>: the two dynamic-data `.7z` archives and the two static-data `.xlsx` sheets. Put them in `ev_offline_rl/data/raw/`.
3. **Open any notebook in Colab.** The first cell of every notebook mounts Drive, installs dependencies and sets paths:

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q pyspark py7zr            # + d3rlpy (notebooks 10-14) and kafka-python (notebook 14)

import os, sys
PROJECT = "/content/drive/MyDrive/ev_offline_rl"
os.chdir(PROJECT)
sys.path.append(f"{PROJECT}/src")
os.environ["PYTHONPATH"] = f"{PROJECT}/src"   # so Spark workers can import evrl
```

**Tested environment:** Python 3.13, PySpark 4.0.5, d3rlpy 2.8.1, Java 21, Kafka 3.9.1 (KRaft mode).

**Runtime:** CPU for notebooks 01–09 and 13–14; **T4 GPU** for notebooks 10–12.

## Running the pipeline

Run the notebooks **in numeric order**. Each one reads the previous outputs from Drive and writes its own.

| Step | Notebook | Produces | Approx. time |
| --- | --- | --- | --- |
| 1 | `02_etl_dev` | `data/parquet/timeseries`, `episodes`, `splits.csv`, `vehicles.csv` | tens of minutes |
| 2 | `04_simulator_validation` | `outputs/sim_validation.png`, validation metrics | a few minutes |
| 3 | `05_clustering` | `data/parquet/episode_clusters`, `outputs/clustering/` | a few minutes |
| 4 | `08_reward_weights` | `outputs/reward_*.csv` (weights already set in `ev_sim.py`) | a few minutes |
| 5 | `09_generate_dataset` | `data/parquet/transitions` (37.2M rows) | ~1 hour |
| 6 | `10_train_offline_rl` (GPU) | `outputs/models/*.d3` | ~2 hours for all four |
| 7 | `11_evaluate` | `outputs/eval_main_*.csv` | ~12 minutes |
| 8 | `12_run_experiments` (GPU) | `outputs/results/runs/*.json` | ~12 minutes per run, 39 runs |
| 9 | `13_results` | figures, `summary.csv`, BC control | ~20 minutes |
| 10 | `14_kafka_demo` | streamed run, demo log and video | a few minutes |

Notebooks 01, 03, 06 and 07 are exploration, development, EDA and benchmarking; they are not required to reproduce the results.

**Important:** large Spark writes go to local disk first, row counts are verified, and only then is the data copied to Drive (`write_then_copy` in `etl.py`). Writing straight to Drive silently dropped rows in our runs.

## Notebook guide

| Notebook | What it does |
| --- | --- |
| `01_explore_data` | First look at raw VED: signals, vehicle types, the 3 EVs, sign conventions and sentinel values |
| `02_etl_dev` | Spark ETL: extracts the archives, cleans, resamples to 1 Hz, segments drives, splits by vehicle, writes Parquet |
| `03_simulator_dev` | Builds and tests the EV + supercapacitor simulator and the rule-based controllers |
| `04_simulator_validation` | Runs the simulator in battery-only mode on 327 real EV segments and compares it with logged battery power |
| `05_clustering` | Computes per-segment driving features and fits k-means driving styles on training vehicles only |
| `06_eda` | Exploratory analysis: distributions, split shift checks, stop time, GPS coverage |
| `07_scalability` | Benchmarks ETL and simulation throughput as data size and worker count grow |
| `08_reward_weights` | Measures reward components on validation segments and calibrates the battery-stress weight from dollar costs |
| `09_generate_dataset` | Generates transitions in parallel with Spark from the three behavior policies |
| `10_train_offline_rl` | Trains BC, TD3+BC, IQL and CQL with d3rlpy on the full training set |
| `11_evaluate` | Closed-loop evaluation of all controllers on 1,000 test segments, with energy correction and paired bootstrap CIs |
| `12_run_experiments` | Runner for Experiments A (volume), B (diversity) and C (quality); set `EXPERIMENT` in cell 1 and run all. The `_Ala`, `_Sam` and `_Alex` copies are the copies each team member ran |
| `13_results` | Aggregates the 39 runs, checks code/eval fingerprints, makes the experiment figures, runs the BC control |
| `14_kafka_demo` | Starts a Kafka broker, streams a real test drive through a producer, and runs TD3+BC and the filter side by side on a live plot |

## Reproducing the main results

After steps 1–7 above, the main comparison is in `outputs/eval_main_summary.csv`. Expected values (corrected reward per test segment, higher is better):

| Controller | Reward | vs. filter |
| --- | --- | --- |
| TD3+BC | −199.85 | +3.2% |
| Low-pass filter | −206.37 | baseline |
| IQL | −207.58 | −0.6% |
| CQL | −225.20 | −9.1% |
| BC | −227.12 | −10.1% |
| Battery-only | −252.40 | −22.3% |

**Experiments:** in `12_run_experiments`, set `EXPERIMENT` to `"A_size"`, `"B_diversity"` and `"C_quality"` in turn, and run all. Finished runs are skipped, so the notebook can be re-run after a Colab disconnect. Then run `13_results`:

- Cell 1 should report **39 runs**, **0 test runs** and a single code and eval fingerprint.
- The 100%-data runs of Experiment A give the headline: **+11.7 reward per segment (+5.7%)**, seeds +10.2 to +13.1.

Each experiment run trains TD3+BC for 50k steps (3 seeds per configuration); the comparison models in step 6 train for 100k steps (BC 50k), which explains the +3.2% vs. +5.7% difference. Exact numbers can vary slightly with hardware and library versions.

## Kafka streaming demo

`14_kafka_demo` runs a single-node Kafka broker (KRaft mode, no ZooKeeper) inside Colab:

1. A **producer** process replays a real urban test drive (vehicle 265, trip 979, 469 s) onto the topic `ev-drive`, one message per second of driving, sped up by `SPEED`.
2. A **consumer** steps two independent simulators, one controlled by TD3+BC and one by the filter.
3. Results go to the topic `ev-control` and a live plot of speed, battery current and supercapacitor SOC.

**To run it:** use a CPU runtime and run cells 0, 1, 4 and 5 (setup, broker, streaming simulator, producer script), then cell 6 to stream. Cell 7 renders a backup video from the saved log.

On the demo drive, TD3+BC scores −168.5 vs. −206.7 for the filter (after energy correction), matching the offline evaluation. The streaming simulator reproduces the batch simulator's rewards exactly.

## Known issues and tips

- **Use PySpark 4.x.** PySpark 3.5 fails on Colab's Python 3.13.
- **Use `importlib.reload`, not `%autoreload`.** `%autoreload` fails on Python 3.13.
- **Set `PYTHONPATH`**, as in the setup cell, or Spark workers can't import `evrl`.
- **Verify large Drive writes.** Write locally, check row counts, then copy (see `write_then_copy`).
- **Don't edit `src/` between experiment runs.** Each result records a fingerprint of the code; mixed fingerprints make runs incomparable, and `13_results` warns about them.
- **Kafka doesn't survive a runtime restart.** Re-run the setup and broker cells before streaming.

## Limitations

- **Simulated storage.** The driving is real, but the battery and supercapacitor are simulated. The simulator matches real EV energy use well (energy R² 0.86, sim/log 0.885), but under-predicts in cold weather (0.77 below 0 °C), most likely because cabin heating is not modeled.
- **Three seeds per configuration.** This is enough for the large effects reported, but not for small differences, such as those between data sizes.
- **One algorithm in the experiments.** Experiments A–C used only TD3+BC. Algorithms that never query unseen actions, such as IQL, may respond differently to the deterministic data in Experiment C.
- **Sensitive to training length.** TD3+BC scored lower at 100k steps than at 50k, and offline RL offers no clean stopping rule without online evaluation.
- **Designed behavior policies.** The three behavior policies were constructed by us; their noise levels shape the Experiment C results.

## Future work

- Run IQL on the data-quality experiment to test whether the clean-data failure is specific to TD3+BC.
- Add seeds to the volume experiment to resolve small differences.
- Model cabin heating and temperature-dependent battery losses in the simulator.
- Train and evaluate on real fleet data with natural driver and controller variation.
- Scale the Spark and Kafka components on a real cluster.

## Acknowledgements

- **Vehicle Energy Dataset** by G. S. Oh, D. J. LeBlanc and H. Peng (University of Michigan).
- **d3rlpy** by T. Seno and M. Imai, for the offline RL implementations.
- **Apache Spark** and **Apache Kafka**.
- The **EECS E6893 Big Data Analytics** teaching team at Columbia University, for guidance throughout the project.
- Earlier work on offline RL for vehicle energy management, in particular Wang et al. (2025), which motivated this project.

## References

1. G. S. Oh, D. J. LeBlanc, and H. Peng, "Vehicle Energy Dataset (VED), a large-scale dataset for vehicle energy consumption research," *IEEE Transactions on Intelligent Transportation Systems*, 2022.
2. S. Fujimoto and S. S. Gu, "A minimalist approach to offline reinforcement learning," *NeurIPS*, 2021. (TD3+BC)
3. I. Kostrikov, A. Nair, and S. Levine, "Offline reinforcement learning with implicit Q-learning," *ICLR*, 2022. (IQL)
4. A. Kumar, A. Zhou, G. Tucker, and S. Levine, "Conservative Q-learning for offline reinforcement learning," *NeurIPS*, 2020. (CQL)
5. S. Levine, A. Kumar, G. Tucker, and J. Fu, "Offline reinforcement learning: Tutorial, review, and perspectives on open problems," arXiv:2005.01643, 2020.
6. T. Seno and M. Imai, "d3rlpy: An offline deep reinforcement learning library," *Journal of Machine Learning Research*, 2022.

See the final report for the full list of references, including related work on hybrid energy storage management.

Group 23, EECS E6893, Fall 2026

