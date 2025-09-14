# generate.py
# Rich synthetic taxi/NEMT trip generator for Denver metro
# Produces a wide trips table plus optional dimension tables

import argparse
import json
import os
import sys
import random
import math
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd

# ---------------- helpers ----------------
def ensure_dir(path: str):
    """Create directory if it doesn't exist, with error handling."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        raise OSError(f"Failed to create directory {path}: {e}")


def save_df(df: pd.DataFrame, outdir: str, name: str):
    """Save DataFrame to CSV with error handling."""
    try:
        ensure_dir(outdir)
        csv_path = os.path.join(outdir, f"{name}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Wrote {csv_path} ({len(df):,} rows)")
        return csv_path
    except Exception as e:
        raise IOError(f"Failed to save {name}.csv: {e}")


def save_meta(outdir: str, name: str, params: dict):
    """Save metadata to JSON with error handling."""
    try:
        meta_path = os.path.join(outdir, f"{name}.meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "params": params
            }, f, indent=2)
        print(f"Wrote {meta_path}")
        return meta_path
    except Exception as e:
        raise IOError(f"Failed to save {name}.meta.json: {e}")


def haversine_miles(lat1, lon1, lat2, lon2):
    """Calculate distance in miles using haversine formula."""
    R = 3958.7613
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    return 2 * R * np.arcsin(np.minimum(1.0, np.sqrt(a)))


_STREET_NAMES = [
    "Colfax","Broadway","Speer","Quebec","Colorado","Federal","Wadsworth",
    "Hampden","Parker","Alameda","Santa Fe","Sheridan","Monaco","Yosemite",
    "Lincoln","Grant","Downing","Washington","Acoma","Larimer","Market",
    "Blake","Champa","Havana","Peoria","Tower","Union","Kipling","Sherman"
]
_STREET_TYPES = ["St","Ave","Blvd","Rd","Dr","Way","Ct","Pl","Ln","Pkwy"]
_DIR = ["N","S","E","W"]
_METRO_CITIES = [
    "Denver","Aurora","Lakewood","Arvada","Westminster","Thornton","Centennial",
    "Littleton","Wheat Ridge","Englewood","Commerce City","Greenwood Village","Broomfield"
]
_ZIPS = [
    "80202","80203","80204","80205","80206","80207","80209","80210","80211","80212","80216","80218","80219","80220",
    "80010","80012","80013","80014","80015","80016","80017",
    "80226","80227","80228",
    "80030","80033",
    "80120","80121","80122","80123",
    "80022","80111","80020"
]

# Moved to params for configurability
@dataclass
class GeoConfig:
    lat_min: float = 39.55
    lat_max: float = 39.95
    lon_min: float = -105.20
    lon_max: float = -104.55
    dia_lat: float = 39.8561
    dia_lon: float = -104.6737


def random_address(rng: np.random.Generator, n: int) -> List[str]:
    """Generate n random addresses efficiently."""
    nums = rng.integers(100, 9999, size=n)
    dirs = rng.choice(_DIR, size=n)
    names = rng.choice(_STREET_NAMES, size=n)
    stypes = rng.choice(_STREET_TYPES, size=n)
    cities = rng.choice(_METRO_CITIES, size=n)
    zips = rng.choice(_ZIPS, size=n)
    return [f"{num} {d} {name} {stype}, {city}, CO {zip_}"
            for num, d, name, stype, city, zip_ in zip(nums, dirs, names, stypes, cities, zips)]


def random_point_in_metro(rng: np.random.Generator, n: int, geo: GeoConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Generate n random lat/lon points in metro area."""
    lat = rng.uniform(geo.lat_min, geo.lat_max, size=n)
    lon = rng.uniform(geo.lon_min, geo.lon_max, size=n)
    return lat, lon


def quantize_zone(lat: float, lon: float, res: float = 0.01, geo: GeoConfig = None) -> str:
    """Simple grid-based zone ID. res is degrees (~1.1 km)."""
    if geo is None:
        geo = GeoConfig()
    qlat = math.floor((lat - geo.lat_min) / res)
    qlon = math.floor((lon - geo.lon_min) / res)
    return f"Z{qlat:03d}{qlon:03d}"


# ---------------- params ----------------
@dataclass
class TripParams:
    n: int = 50_000
    start_date: str = "2024-01-01"
    days: int = 90
    seed: int = 42
    min_distance_mi: float = 0.5
    max_distance_mi: float = 60.0
    mean_speed_mph: float = 18.0
    speed_std: float = 5.0
    load_unload_min: Tuple[int, int] = (2, 8)
    pickup_jitter_min: Tuple[int, int] = (-10, 30)
    no_show_rate: float = 0.08
    cancel_rate: float = 0.05
    cancel_split_rider: float = 0.75
    wheelchair_rate: float = 0.12
    shared_ride_rate: float = 0.22
    service_types: Tuple[str, ...] = ("on_demand", "paratransit", "voucher")
    service_weights: Tuple[float, ...] = (0.6, 0.3, 0.1)
    base_flag: float = 3.50
    per_mile: float = 2.75
    per_min: float = 0.40
    booking_fee: float = 1.25
    airport_fee: float = 4.00
    toll_prob: float = 0.08
    toll_amt_minmax: Tuple[float, float] = (1.0, 9.0)
    fuel_price_usd_per_gal: float = 3.60
    mpg_sedan: float = 26.0
    mpg_van: float = 18.0
    write_dimensions: bool = True
    geo: GeoConfig = field(default_factory=GeoConfig)


# ---------------- environment models ----------------
def build_weather(start: datetime, days: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate daily weather data with seasonal patterns."""
    dates = pd.date_range(start, periods=days, freq="D")
    doy = dates.dayofyear.values
    temp = 45 + 25 * np.sin(2 * np.pi * (doy - 200) / 365.0) + rng.normal(0, 6, size=days)
    precip_prob = 0.12 + 0.18 * np.sin(2 * np.pi * (doy - 180) / 365.0)
    precip = rng.binomial(1, np.clip(precip_prob, 0.03, 0.5), size=days)
    precip_in = precip * np.clip(rng.gamma(1.2, 0.4, size=days), 0, 3.0)
    snow_in = ((temp < 34) & (precip == 1)) * np.clip(rng.gamma(1.5, 0.6, size=days), 0, 8.0)
    wind_mph = np.clip(rng.normal(8, 3, size=days), 0, 40)
    severity = np.clip((precip_in / 2.0) + (snow_in / 6.0) + (wind_mph / 40.0), 0, 1.5)
    return pd.DataFrame({
        "date": dates.date,
        "temp_f": temp.round(1),
        "precip_in": precip_in.round(2),
        "snow_in": snow_in.round(2),
        "wind_mph": wind_mph.round(1),
        "weather_severity": np.clip(severity, 0, 1.0).round(3)
    })


def build_traffic_profile(rng: np.random.Generator) -> pd.DataFrame:
    """Generate hourly traffic profile with demand and speed multipliers."""
    hours = np.arange(24)
    demand = 0.4 + 1.0 * np.exp(-((hours - 8) / 3.0) ** 2) + 1.2 * np.exp(-((hours - 17) / 3.5) ** 2)
    demand = demand / demand.max()
    traffic_mult = 1.0 + 0.35 * np.exp(-((hours - 8) / 2.5) ** 2) + 0.45 * np.exp(-((hours - 17) / 3.0) ** 2)
    traffic_mult = traffic_mult * rng.normal(1.0, 0.03, size=24)
    return pd.DataFrame({"hour": hours, "demand_idx": demand, "traffic_mult": traffic_mult})


# ---------------- core generator ----------------
def generate_denver_trips(p: TripParams) -> Dict[str, pd.DataFrame]:
    """Generate synthetic trip data with associated dimension tables."""
    rng = np.random.default_rng(p.seed)
    rng_py = random.Random(p.seed)
    start = datetime.fromisoformat(p.start_date)

    # Environment
    weather = build_weather(start, p.days, rng)
    traffic = build_traffic_profile(rng)

    # Pickup timestamps
    hours = np.arange(24)
    demand_weight = traffic["demand_idx"].values
    demand_weight = demand_weight / demand_weight.sum()

    day_offsets = rng.integers(0, p.days, size=p.n)
    base_days = np.array([start + timedelta(days=int(d)) for d in day_offsets])
    chosen_hour = rng.choice(hours, size=p.n, p=demand_weight)
    chosen_min = rng.integers(0, 60, size=p.n)
    actual_pickup_dt = pd.to_datetime([
        base_days[i].replace(hour=int(chosen_hour[i]), minute=int(chosen_min[i]), second=0)
        for i in range(p.n)
    ])
    trip_date = pd.DatetimeIndex(actual_pickup_dt).date
    dow = pd.DatetimeIndex(actual_pickup_dt).dayofweek

    # Scheduled times
    jitter = rng.integers(p.pickup_jitter_min[0], p.pickup_jitter_min[1] + 1, size=p.n)
    scheduled_dt = actual_pickup_dt - pd.to_timedelta(jitter, unit="m")

    # OD generation with vectorized distance check
    o_lat, o_lon = random_point_in_metro(rng, p.n, p.geo)
    d_lat, d_lon = random_point_in_metro(rng, p.n, p.geo)
    dist = haversine_miles(o_lat, o_lon, d_lat, d_lon)

    # Filter and retry for invalid distances
    valid = (dist >= p.min_distance_mi) & (dist <= p.max_distance_mi)
    retries = 0
    while not valid.all() and retries < 5:
        invalid = ~valid
        o_lat[invalid], o_lon[invalid] = random_point_in_metro(rng, invalid.sum(), p.geo)
        d_lat[invalid], d_lon[invalid] = random_point_in_metro(rng, invalid.sum(), p.geo)
        dist[invalid] = haversine_miles(o_lat[invalid], o_lon[invalid], d_lat[invalid], d_lon[invalid])
        valid = (dist >= p.min_distance_mi) & (dist <= p.max_distance_mi)
        retries += 1

    # Fallback for remaining invalid distances
    invalid = ~valid
    if invalid.any():
        o_lat[invalid] = o_lat[invalid]
        o_lon[invalid] = o_lon[invalid]
        d_lat[invalid] = o_lat[invalid]
        d_lon[invalid] = np.minimum(p.geo.lon_max, o_lon[invalid] + 0.01)
        dist[invalid] = haversine_miles(o_lat[invalid], o_lon[invalid], d_lat[invalid], d_lon[invalid])

    # Zones and addresses
    pickup_addr = random_address(rng, p.n)
    dropoff_addr = random_address(rng, p.n)
    o_zone = [quantize_zone(o_lat[i], o_lon[i], geo=p.geo) for i in range(p.n)]
    d_zone = [quantize_zone(d_lat[i], d_lon[i], geo=p.geo) for i in range(p.n)]

    # Base speed with traffic and weather adjustments
    base_speed = np.clip(rng.normal(p.mean_speed_mph, p.speed_std, size=p.n), 8, 60)
    traffic_mult_map = dict(zip(traffic["hour"], traffic["traffic_mult"]))
    hour_mult = np.array([traffic_mult_map[int(h)] for h in chosen_hour])
    weather_map = weather.set_index("date")["weather_severity"].to_dict()
    wsev = np.array([weather_map[d] for d in trip_date])
    weather_mult = 1.0 + 0.25 * wsev

    # Prevent division by zero
    speed_divisor = np.maximum(hour_mult * weather_mult, 0.01)
    effective_speed = base_speed / speed_divisor

    # Pre and post load times
    pre_min = rng.integers(p.load_unload_min[0], p.load_unload_min[1] + 1, size=p.n)
    post_min = rng.integers(p.load_unload_min[0], p.load_unload_min[1] + 1, size=p.n)

    # Shared ride detour
    shared = rng.random(p.n) < p.shared_ride_rate
    detour_factor = np.where(shared, rng.uniform(1.05, 1.35, size=p.n), 1.0)

    drive_min = (dist * detour_factor / np.maximum(effective_speed, 5)) * 60.0
    duration_min = np.clip(drive_min + pre_min + post_min, 5, 240)

    # Driver arrival and wait time
    arrive_offset = rng.integers(-6, 9, size=p.n)
    driver_arrival_dt = scheduled_dt + pd.to_timedelta(arrive_offset, unit="m")
    wait_min = np.clip(((actual_pickup_dt - driver_arrival_dt) / np.timedelta64(1, 'm')).astype(float), 0, None)
    dropoff_dt = actual_pickup_dt + pd.to_timedelta(duration_min, unit="m")

    # Fleet and drivers
    first_names = ["Ahmed","Omar","Ali","Mo","John","Carlos","David","Samir","Yusuf","Adam","Chris","Khaled","Noah","Ethan","Alaa","Ibrahim"]
    last_names = ["Gad","Hassan","Ramirez","Walker","Johnson","Lopez","Nguyen","Brown","Davis","Ali","Hernandez","Diaz","Wilson","Khan","Mustafa"]
    n_drivers = 350
    drivers = [f"{rng_py.choice(first_names)} {rng_py.choice(last_names)}" for _ in range(n_drivers)]
    driver_id = [f"DRV{1000+i:04d}" for i in range(n_drivers)]
    driver_map = dict(zip(drivers, driver_id))
    veh_ids = [f"{1000+i}" for i in range(n_drivers)]
    vehicle_type = ["sedan" if rng.random() > 0.35 else "van" for _ in range(n_drivers)]

    assigned_idx = rng.integers(0, n_drivers, size=p.n)
    assigned_drivers = [drivers[i] for i in assigned_idx]
    assigned_driver_id = [driver_map[d] for d in assigned_drivers]
    assigned_cabs = [veh_ids[i] for i in assigned_idx]
    assigned_vtype = [vehicle_type[i] for i in assigned_idx]

    # Riders
    n_riders = max(2000, p.n // 5)
    rider_ids = [f"RID{200000+i:06d}" for i in range(n_riders)]
    rider_idx = rng.integers(0, n_riders, size=p.n)
    rider_id = [rider_ids[i] for i in rider_idx]
    wheelchair = rng.random(p.n) < p.wheelchair_rate

    # Service type
    service = rng.choice(np.array(p.service_types), p=p.service_weights, size=p.n)

    # Fare and tips
    demand_idx_map = dict(zip(traffic["hour"], traffic["demand_idx"]))
    dem = np.array([demand_idx_map[int(h)] for h in chosen_hour])
    surge = np.clip(rng.normal(1.0 + 0.30 * dem + 0.20 * wsev, 0.10, size=p.n), 0.8, 2.2)

    base_flag = p.base_flag
    vtype_arr = np.array(assigned_vtype)
    per_mile = p.per_mile * np.where(vtype_arr == "van", 1.05, 1.0)
    per_min = p.per_min

    fare_raw = surge * (base_flag + per_mile * dist * detour_factor + per_min * (duration_min / 2.0))

    # Fees and tolls
    airport_dist = haversine_miles(np.array([p.geo.dia_lat] * p.n), np.array([p.geo.dia_lon] * p.n), o_lat, o_lon)
    airport_dist2 = haversine_miles(np.array([p.geo.dia_lat] * p.n), np.array([p.geo.dia_lon] * p.n), d_lat, d_lon)
    airport_trip = (airport_dist < 3.0) | (airport_dist2 < 3.0)
    airport_fee = airport_trip.astype(float) * p.airport_fee

    toll_flag = rng.random(p.n) < p.toll_prob
    toll_amt = np.where(toll_flag, rng.uniform(p.toll_amt_minmax[0], p.toll_amt_minmax[1], size=p.n), 0.0)

    booking_fee = np.full(p.n, p.booking_fee)

    fare = fare_raw + booking_fee + airport_fee + toll_amt
    fare = np.round(fare, 2)

    zero_tip_mask = rng.random(p.n) < 0.18
    tip_rate = np.clip(rng.gamma(shape=2.0, scale=0.09, size=p.n), 0.0, 0.35)
    tip_rate[zero_tip_mask] = 0.0
    tips = np.round(fare * tip_rate, 2)

    # Payment
    pay_methods = np.array(["card", "cash", "voucher", "account"])
    pay_weights = np.array([0.62, 0.14, 0.18, 0.06])
    payment_method = rng.choice(pay_methods, p=pay_weights, size=p.n)

    # Outcomes
    cancel_mask = rng.random(p.n) < p.cancel_rate
    cancel_by_rider = rng.random(p.n) < p.cancel_split_rider
    cancel_code = np.where(cancel_by_rider, "canceled by rider", "canceled by dispatcher")
    no_show_mask = (~cancel_mask) & (rng.random(p.n) < p.no_show_rate * (1 + 0.4 * wsev))
    completed_mask = ~(cancel_mask | no_show_mask)

    trip_status = np.where(cancel_mask, cancel_code, np.where(no_show_mask, "no show", "completed"))

    # Apply business rules
    pickuptime = actual_pickup_dt.to_numpy(dtype="datetime64[ns]")
    dropofftime = dropoff_dt.to_numpy(dtype="datetime64[ns]")
    distance = np.round(dist * detour_factor, 2).copy()
    fare_final = fare.copy()
    tips_final = tips.copy()

    # Fixed: Generate cancel_fee only for rider-canceled trips within cancel_mask
    rider_cancel_mask = cancel_mask & cancel_by_rider
    n_rider_cancels = rider_cancel_mask.sum()
    cancel_fee_rider = rng.uniform(3, 8, size=n_rider_cancels)
    cancel_fee = np.zeros(p.n)
    if n_rider_cancels > 0:
        cancel_fee[rider_cancel_mask] = cancel_fee_rider
    bad_mask = cancel_mask | no_show_mask
    pickuptime[bad_mask] = np.datetime64('NaT')
    dropofftime[bad_mask] = np.datetime64('NaT')
    distance[bad_mask] = 0.00
    tips_final[bad_mask] = 0.00
    fare_final[cancel_mask] = np.round(cancel_fee[cancel_mask] + booking_fee[cancel_mask], 2)
    fare_final[no_show_mask] = 0.00

    # SLA metrics
    early_late_min = ((pd.to_datetime(pickuptime) - pd.to_datetime(scheduled_dt)) / np.timedelta64(1, 'm')).astype(float)
    on_time_pickup = (early_late_min >= -15) & (early_late_min <= 15)

    # Operational metrics
    wait_min = np.where(completed_mask, wait_min, 0.0)
    dwell_min = np.where(completed_mask, rng.uniform(1.0, 6.0, size=p.n), 0.0)

    # Cost and emissions
    mpg = np.where(vtype_arr == "van", p.mpg_van, p.mpg_sedan)
    fuel_gal = np.where(completed_mask, np.maximum(distance / mpg, 0), 0)
    fuel_cost = fuel_gal * p.fuel_price_usd_per_gal
    co2_lb = fuel_gal * 19.6

    driver_payout = np.where(completed_mask, 0.55 * fare_final + tips_final, 0.15 * fare_final)
    company_take = np.maximum(fare_final + tips_final - driver_payout - toll_amt - fuel_cost, 0)

    # Booking ID
    ymd = pd.DatetimeIndex(actual_pickup_dt).strftime("%Y%m%d")
    seq = np.arange(1, p.n + 1)
    booking_id = np.array([f"DEN-{d}-{i:05d}" for d, i in zip(ymd, seq)])

    # Assemble DataFrame
    df = pd.DataFrame({
        "trip_date": trip_date.astype(str),
        "dow": dow,
        "hour": chosen_hour,
        "bookingId": booking_id,
        "service_type": service,
        "scheduledTime": scheduled_dt.astype("datetime64[ns]"),
        "driver_arrival": driver_arrival_dt.astype("datetime64[ns]"),
        "pickuptime": pickuptime,
        "dropoff_time": dropofftime,
        "pickup_address": pickup_addr,
        "dropoff_address": dropoff_addr,
        "o_lat": np.round(o_lat, 6),
        "o_lon": np.round(o_lon, 6),
        "d_lat": np.round(d_lat, 6),
        "d_lon": np.round(d_lon, 6),
        "o_zone": o_zone,
        "d_zone": d_zone,
        "distance_mi": distance,
        "shared_ride": shared,
        "wheelchair": wheelchair,
        "wait_min": np.round(wait_min, 2),
        "dwell_min": np.round(dwell_min, 2),
        "duration_min": np.round(duration_min, 1),
        "airport_trip": airport_trip,
        "toll_amt": np.round(toll_amt, 2),
        "fare": np.round(fare_final, 2),
        "tips": np.round(tips_final, 2),
        "payment_method": payment_method,
        "driver_name": assigned_drivers,
        "driver_id": assigned_driver_id,
        "vehicle_id": assigned_cabs,
        "vehicle_type": assigned_vtype,
        "fuel_gal": np.round(fuel_gal, 3),
        "fuel_cost": np.round(fuel_cost, 2),
        "co2_lb": np.round(co2_lb, 2),
        "driver_payout": np.round(driver_payout, 2),
        "company_take": np.round(company_take, 2),
        "trip_status": trip_status,
        "on_time_pickup": on_time_pickup,
        "early_late_min": np.round(np.where(np.isfinite(early_late_min), early_late_min, 0), 1),
        "weather_severity": wsev
    })

    # Sanity checks with conditional handling
    completed = df["trip_status"] == "completed"
    noshow = df["trip_status"] == "no show"
    canceled = df["trip_status"].str.startswith("canceled")

    if completed.any():
        c = df.loc[completed]
        assert (c["pickuptime"] >= c["scheduledTime"] - pd.Timedelta(minutes=30)).all()
        assert (c["dropoff_time"] > c["pickuptime"]).all()
        assert c["distance_mi"].between(p.min_distance_mi, p.max_distance_mi * 1.6).all()

    if noshow.any():
        n = df.loc[noshow]
        assert n["pickuptime"].isna().all()
        assert n["dropoff_time"].isna().all()
        assert (n["distance_mi"] == 0).all()
        assert (n["tips"] == 0).all()

    if canceled.any():
        z = df.loc[canceled]
        assert z["pickuptime"].isna().all()
        assert z["dropoff_time"].isna().all()
        assert (z["distance_mi"] == 0).all()

    # Dimension tables
    dim_drivers = pd.DataFrame({
        "driver_id": driver_id,
        "driver_name": drivers,
        "hire_date": pd.to_datetime(start) - pd.to_timedelta(np.random.default_rng(p.seed + 7).integers(30, 1800, size=n_drivers), unit="D"),
        "rating": np.round(np.clip(np.random.default_rng(p.seed + 9).normal(4.7, 0.25, size=n_drivers), 3.0, 5.0), 2)
    })

    dim_vehicles = pd.DataFrame({
        "vehicle_id": veh_ids,
        "vehicle_type": vehicle_type,
        "plate": [f"CO-{rng_py.randint(100, 999)}-{rng_py.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}{rng_py.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}" for _ in veh_ids],
        "year": [int(np.clip(int(rng.normal(2017, 3)), 2010, 2024)) for _ in veh_ids]
    })

    dim_riders = pd.DataFrame({
        "rider_id": rider_ids,
        "vip": np.random.default_rng(p.seed + 11).random(len(rider_ids)) < 0.05,
        "ada_eligible": np.random.default_rng(p.seed + 13).random(len(rider_ids)) < 0.35,
        "payment_default": np.random.default_rng(p.seed + 15).choice(["card", "voucher", "cash", "account"], size=len(rider_ids), p=[0.6, 0.2, 0.15, 0.05])
    })

    weather_by_day = weather.copy()

    return {
        "trips": df,
        "drivers": dim_drivers,
        "vehicles": dim_vehicles,
        "riders": dim_riders,
        "weather": weather_by_day
    }


# ---------------- CLI ----------------
def main(argv=None):
    """Command-line interface for generating Denver trip data."""
    if argv is None:
        argv = sys.argv[1:]
    ap = argparse.ArgumentParser(description="Denver trips synthetic data generator")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--start_date", type=str, default="2024-01-01")
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_show_rate", type=float, default=0.08)
    ap.add_argument("--cancel_rate", type=float, default=0.05)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--write_dimensions", action="store_true")
    args, _ = ap.parse_known_args(argv)

    # Validate arguments
    if args.n <= 0:
        raise ValueError("Number of trips (--n) must be positive")
    try:
        datetime.fromisoformat(args.start_date)
    except ValueError:
        raise ValueError("Invalid start_date format, use YYYY-MM-DD")
    if args.days <= 0:
        raise ValueError("Number of days (--days) must be positive")
    if not (0 <= args.no_show_rate <= 1):
        raise ValueError("No-show rate must be between 0 and 1")
    if not (0 <= args.cancel_rate <= 1):
        raise ValueError("Cancel rate must be between 0 and 1")

    # Improved outdir validation: Skip if parent is empty (CWD), else check existence
    parent_dir = os.path.dirname(args.outdir)
    if parent_dir and not os.path.isdir(parent_dir):
        raise ValueError(f"Parent directory for {args.outdir} ({parent_dir}) does not exist")

    params = TripParams(
        n=args.n,
        start_date=args.start_date,
        days=args.days,
        seed=args.seed,
        no_show_rate=args.no_show_rate,
        cancel_rate=args.cancel_rate,
        write_dimensions=args.write_dimensions
    )

    d = generate_denver_trips(params)

    # Save outputs
    save_df(d["trips"], args.outdir, "denver_trips")
    if params.write_dimensions:
        save_df(d["drivers"], args.outdir, "drivers")
        save_df(d["vehicles"], args.outdir, "vehicles")
        save_df(d["riders"], args.outdir, "riders")
        save_df(d["weather"], args.outdir, "weather_by_day")
    save_meta(args.outdir, "denver_trips", asdict(params))


if __name__ == "__main__":
    main()