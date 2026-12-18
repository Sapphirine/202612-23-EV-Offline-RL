import glob, os, shutil
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

# Settings
CFG = dict(
    dt=1.0,
    max_gap_s=10.0,
    min_segment_s=120,
    smooth_s=5,
    max_abs_accel=5.0,
    hv_max_gap_s=15.0,
    stop_mps=0.5,
    max_speed_kmh=200.0,
    lat_range=(41.8, 42.8),
    lon_range=(-84.3, -83.2),
    split_seed=42,
    test_frac=0.15, 
    val_frac=0.15
)

# Renaming columns to shorter names
RENAME = {
    "DayNum": "day_num", "VehId": "veh_id", "Trip": "trip", 
    "Timestamp(ms)":"ts_ms", "Latitude[deg]": "lat", "Longitude[deg]": "lon",
    "Vehicle Speed[km/h]": "speed_kmh", "OAT[DegC]": "oat_c",
    "Air Conditioning Power[Watts]": "ac_power_w", "Heater Power[Watts]": "heater_power_w",
    "HV Battery Current[A]": "hv_current_a", "HV Battery SOC[%]": "hv_soc_pct",
    "HV Battery Voltage[V]": "hv_voltage_v",
}

# Defining Output columns and types
SCHEMA = ("veh_id int, trip int, seg int, veh_type string, day_num double, t int, "
          "speed_mps double, speed_raw_mps double, accel_mps2 double, accel_outlier int, dist_m double, "
          "lat double, lon double, oat_c double, ac_power_w double, heater_power_w double, "
          "hv_current_a double, hv_voltage_v double, hv_soc_pct double, stop_start int")

COLS = [c.split()[0] for c in SCHEMA.split(", ")]

# Loading
# Defining function to unzip the VED .7z archives to fast local disk
def extract_raw(raw_dir, local_dir="/content/raw_csv"):
    import py7zr
    os.makedirs(local_dir, exist_ok=True)
    if len(glob.glob(f"{local_dir}/*.csv")) < 54:
        for part in sorted(glob.glob(f"{raw_dir}/*.7z")):
            with py7zr.SevenZipFile(part, "r") as z:
                z.extractall(local_dir)
    return local_dir

# Defining function to read all weekly CSVs, keep and rename needed columns, and make IDs integers
def load_raw(spark, csv_dir):
    # Reading every CSV in parallel
    raw = (spark.read.option("header", True).option("nanValue", "NaN")
       .option("inferSchema", True).csv(f"{csv_dir}/*.csv"))
    # Selecting and renaming 
    df = raw.select([F.col(f"`{old}`").alias(new) for old, new in RENAME.items()])
    return df.withColumn("veh_id", F.col("veh_id").cast("int")).withColumn("trip", F.col("trip").cast("int"))

# Defining function to combine the two static sheets into one table
def load_vehicles(RAW):
    # Loading both sheets
    ice = pd.read_excel(f"{RAW}/VED_Static_Data_ICE&HEV.xlsx").rename(columns={"Vehicle Type": "veh_type"})
    ev = pd.read_excel(f"{RAW}/VED_Static_Data_PHEV&EV.xlsx").rename(columns={"EngineType": "veh_type"})
    # Stacking them and keeping useful columns, then renaming and saving for ETL
    static = pd.concat([ice, ev])[["VehId", "veh_type", "Vehicle Class", "Generalized_Weight"]]
    static.columns = ["veh_id", "veh_type", "veh_class", "weight_lb"]
    return static


# Cleaning
# Defining function to convert NaN to Null, drop unusable/impossible/duplicate rows, null bad GPS and empty battery readings
def clean(df):
    num_cols = [c for c, t in df.dtypes if t in ("double", "float")]
    df = df.select([F.when(F.isnan(c), None).otherwise(F.col(c)).alias(c) if c in num_cols else F.col(c)
                    for c in df.columns])

    # Performing cleaning
    df = (df.dropna(subset=["veh_id", "trip", "ts_ms", "speed_kmh"])
            .filter(F.col("speed_kmh").between(0, CFG["max_speed_kmh"]))
            .dropDuplicates(["veh_id", "trip", "ts_ms"]))
    
    # Checking GPS readings in the right range
    in_box = F.col("lat").between(*CFG["lat_range"]) & F.col("lon").between(*CFG["lon_range"])
    df = df.withColumn("lat", F.when(in_box, F.col("lat"))).withColumn("lon", F.when(in_box, F.col("lon")))

    # If Battery voltage <= 0, it means no reading or null
    good_hv = F.col("hv_voltage_v") > 0
    for c in ["hv_voltage_v", "hv_current_a", "hv_soc_pct"]:
        df = df.withColumn(c, F.when(good_hv, F.col(c)))
    return df


# Resampling
# Defining function to perform linear interpolation onto t_new but NaN wherever the surrounding
# real samples are > max_gap apart
def interp_limited(t_new, t_old, y_old, max_gap):
    ok = ~np.isnan(y_old)
    if ok.sum() < 2:
        return np.full(len(t_new), np.nan)
    t_ok, y_ok = t_old[ok], y_old[ok]
    y = np.interp(t_new, t_ok, y_ok, left=np.nan, right=np.nan)

    # Computing Distance between the real samples on either side of each new point
    idx = np.clip(np.searchsorted(t_ok, t_new), 1, len(t_ok) - 1)
    y[(t_ok[idx] - t_ok[idx - 1]) > max_gap] = np.nan
    return y

# Defining function to resample trip
def resample_trip(pdf):
    # Sorting by time
    pdf = pdf.sort_values("ts_ms")
    t = pdf.ts_ms.to_numpy() / 1000.0

    # Splitting into segments wherever the logger went silent for too long
    seg_id = np.concatenate([[0], np.cumsum(np.diff(t) > CFG["max_gap_s"])])

    out = []
    for s in np.unique(seg_id):
        m = seg_id == s 
        ts, part = t[m], pdf[m]
        if ts[-1] - ts[0] < CFG["min_segment_s"]:
            continue


        # Creating uniform 1 second grid and interpolating speed onto it
        grid = np.arange(np.ceil(ts[0]), np.floor(ts[-1]) + 1e-9, CFG["dt"])
        speed_raw = np.interp(grid, ts, part.speed_kmh.to_numpy()) / 3.6

        # Computing smooth speed and then deriving acceleration and cumulative distance
        speed = pd.Series(speed_raw).rolling(CFG["smooth_s"], center=True, min_periods=1).mean().to_numpy()
        accel = np.gradient(speed, CFG["dt"])
        outlier = (np.abs(accel) > CFG["max_abs_accel"]).astype(int)
        accel = np.clip(accel, -CFG["max_abs_accel"], CFG["max_abs_accel"])
        dist = np.cumsum(speed * CFG["dt"])


        # Computing other signals: GPS with the normal gap limit and slow battery/HVAC signals with their own limit
        def g(col, gap):
            return interp_limited(grid, ts, part[col].to_numpy(dtype=float), gap)
        sig = {c: g(c, CFG["max_gap_s"]) for c in ["lat", "lon", "oat_c"]}
        sig |= {c: g(c, CFG["hv_max_gap_s"]) for c in 
                  ["ac_power_w", "heater_power_w", "hv_current_a", "hv_voltage_v", "hv_soc_pct"]}

        # Marking each moment the car comes to a stop
        stopped = speed < CFG["stop_mps"]
        stop_start = np.concatenate([[0], (stopped[1:] & ~stopped[:-1]).astype(int)])

        out.append(pd.DataFrame({
            "veh_id": int(pdf.veh_id.iloc[0]), "trip": int(pdf.trip.iloc[0]), "seg": int(s),
            "veh_type": pdf.veh_type.iloc[0], "day_num": float(pdf.day_num.iloc[0]), 
            "t": (grid - grid[0]).astype(int), "speed_mps": speed, "speed_raw_mps": speed_raw,
            "accel_mps2": accel, "accel_outlier": outlier, "dist_m": dist, **sig, "stop_start": stop_start,  
        }))
    
    return pd.concat(out)[COLS] if out else pd.DataFrame(columns=COLS)


# Defining function to split features by Vehicle, stratified by vehicle type, fixed seed
def make_splits(vehicles):
    # Assigning every vehicle to train/val/test (by vehicle)
    rng = np.random.default_rng(CFG["split_seed"])

    # For each vehicle type, shuffle then split 70/15/15 for train/val/test
    rows = []
    for vt, grp in vehicles.groupby("veh_type"):
        ids = rng.permutation(grp.veh_id.to_numpy())
        n_test = max(1, round(CFG["test_frac"] * len(ids)))
        n_val = max(1, round(CFG["val_frac"] * len(ids)))
        for i, v in enumerate(ids):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            rows.append({"veh_id": int(v), "veh_type": vt, "split": split})
    return pd.DataFrame(rows)

# Defining function to create one row per segment with driving-style features (for clustering)
def segment_features(ts):
    ep = ts.groupBy("veh_id", "trip", "seg", "veh_type", "split").agg(
        F.count("*").alias("duration_s"),
        (F.max("dist_m") / 1000).alias("dist_km"),
        F.mean("speed_mps").alias("mean_speed"),
        F.max("speed_mps").alias("max_speed"),
        F.stddev("accel_mps2").alias("accel_std"),
        F.mean(F.when(F.col("accel_mps2") > 0, F.col("accel_mps2"))).alias("mean_pos_accel"),
        F.mean((F.col("speed_mps") < CFG["stop_mps"]).cast("int")).alias("idle_frac"),
        F.sum("stop_start").alias("n_stops"),
        F.mean("oat_c").alias("mean_oat_c"),
        F.max(F.col("hv_current_a").isNotNull().cast("int")).alias("has_battery_data"),
    )

    # Defining Stops per km
    return ep.withColumn("stops_per_km", F.when(F.col("dist_km") > 0.5, F.col("n_stops") / F.col("dist_km")))


# Defining function to write to local disk, verify the row count, then copy to drive in one go
def write_then_copy(spark, df, local_path, drive_path, partition_by=None, n_files=8):
    w = df.repartition(n_files, partition_by) if partition_by else df.repartition(n_files)
    w = w.write.mode("overwrite")
    (w.partitionBy(partition_by) if partition_by else w).parquet(local_path)
    n = spark.read.parquet(local_path).count()
    shutil.rmtree(drive_path, ignore_errors=True)
    shutil.copytree(local_path, drive_path)
    return n

# Defining function to run Full pipeline
def run_etl(spark, project):
    raw_dir, out_dir, work = f"{project}/data/raw", f"{project}/data/parquet", "/content/work"
    os.makedirs(out_dir, exist_ok=True); os.makedirs(f"{project}/outputs", exist_ok=True)

    # Loading and cleaning
    df = load_raw(spark, extract_raw(raw_dir))
    vehicles = load_vehicles(raw_dir)
    vehicles.to_csv(f"{out_dir}/vehicles.csv", index=False)
    ret = [{"stage": "raw", "rows": df.count(), "trips": df.select("veh_id", "trip").distinct().count()}]
    df = clean(df).join(F.broadcast(spark.createDataFrame(vehicles[["veh_id", "veh_type"]])), "veh_id", "left")
    ret.append({"stage": "cleaned", "rows": df.count(), "trips": df.select("veh_id", "trip").distinct().count()})

    # Resampling every trip in parallel and attaching split
    splits = make_splits(vehicles)
    splits.to_csv(f"{out_dir}/splits.csv", index=False)
    hz = df.groupBy("veh_id", "trip").applyInPandas(resample_trip, schema=SCHEMA)
    hz = hz.join(F.broadcast(spark.createDataFrame(splits[["veh_id", "split"]])), "veh_id", "left")
    n = write_then_copy(spark, hz, f"{work}/timeseries", f"{out_dir}/timeseries", partition_by="split")

    # Segment features
    ts = spark.read.parquet(f"{work}/timeseries")
    ret.append({"stage": "resampled 1 Hz (segments >= 2 min)", "rows": n,
                "trips": ts.select("veh_id", "trip").distinct().count()})
    write_then_copy(spark, segment_features(ts), f"{work}/episodes", f"{out_dir}/episodes", n_files=1)

    retention = pd.DataFrame(ret)
    retention.to_csv(f"{project}/outputs/retention.csv", index=False)
    return retention