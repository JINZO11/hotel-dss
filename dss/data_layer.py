"""
DATA MANAGEMENT SUBSYSTEM (Sprague & Carlson - DBMS layer)

Responsibilities
----------------
* Load the public Hotel Booking Demand dataset (Antonio, Almeida & Nunes, 2019)
  from CSV into a local SQLite database (data/hotel_dss.db).
* Clean the data and derive the decision parameters that the model base needs:
  - gross nightly room demand per market segment
  - average daily rate (ADR) per segment
  - cancellation and no-show rates per segment
  - an empirical capacity estimate
  - data-driven scenario multipliers for demand and cancellations
* Store and retrieve saved What-If scenarios (scenario repository).

No optimisation logic and no user-interface code lives in this module.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "hotel_bookings.csv"
DB_PATH = DATA_DIR / "hotel_dss.db"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Segments modelled by the DSS. Aviation is merged into Corporate (both are
# negotiated business rates); Complementary (ADR ~ 0) and Undefined are excluded
# because they are not revenue-generating sellable demand.
SEGMENT_MAP = {
    "Online TA": "Online TA",
    "Offline TA/TO": "Offline TA/TO",
    "Direct": "Direct",
    "Corporate": "Corporate",
    "Aviation": "Corporate",
    "Groups": "Groups",
}
SEGMENTS = ["Direct", "Online TA", "Offline TA/TO", "Corporate", "Groups"]


@dataclass
class SegmentParams:
    segment: str
    adr: float            # average daily rate (EUR)
    cancel_rate: float    # share of bookings cancelled before arrival
    noshow_rate: float    # share of bookings that never show up
    demand: float         # mean gross room requests per night (incl. later cancellations)
    bookings: int         # number of bookings used for the estimate

    @property
    def show_rate(self) -> float:
        return max(0.0, 1.0 - self.cancel_rate - self.noshow_rate)


# ---------------------------------------------------------------------------
# Database construction
# ---------------------------------------------------------------------------
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["segment"] = df["market_segment"].map(SEGMENT_MAP)
    df = df[df["segment"].notna()]
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    # remove obvious data errors: zero-night stays, negative/extreme ADR
    df = df[(df["nights"] > 0) & (df["adr"] > 0) & (df["adr"] < 1000)]
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-"
        + df["arrival_date_day_of_month"].astype(str), format="%Y-%B-%d")
    df["is_noshow"] = (df["reservation_status"] == "No-Show").astype(int)
    df["is_cancel"] = (df["reservation_status"] == "Canceled").astype(int)
    cols = ["hotel", "segment", "arrival_date", "arrival_date_month", "nights",
            "adr", "is_cancel", "is_noshow", "lead_time", "deposit_type",
            "customer_type"]
    out = df[cols].rename(columns={"arrival_date_month": "month"}).reset_index(drop=True)
    out["arrival_date"] = out["arrival_date"].dt.strftime("%Y-%m-%d")
    return out


def _expand_nights(bk: pd.DataFrame) -> pd.DataFrame:
    """One row per (booking, stay night) -> lets us count rooms requested per night."""
    reps = bk["nights"].to_numpy()
    idx = np.repeat(np.arange(len(bk)), reps)
    offsets = np.concatenate([np.arange(n) for n in reps])
    start = pd.to_datetime(bk["arrival_date"]).to_numpy()[idx]
    stay = start + offsets.astype("timedelta64[D]")
    nights = pd.DataFrame({
        "hotel": bk["hotel"].to_numpy()[idx],
        "segment": bk["segment"].to_numpy()[idx],
        "stay_date": pd.to_datetime(stay),
        "is_cancel": bk["is_cancel"].to_numpy()[idx],
        "is_noshow": bk["is_noshow"].to_numpy()[idx],
    })
    nights["realised"] = 1 - nights["is_cancel"] - nights["is_noshow"]
    daily = (nights.groupby(["hotel", "stay_date", "segment"])
             .agg(requested=("realised", "size"), occupied=("realised", "sum"),
                  cancelled=("is_cancel", "sum"))
             .reset_index())
    daily["month"] = daily["stay_date"].dt.month_name()
    daily["stay_date"] = daily["stay_date"].dt.strftime("%Y-%m-%d")
    return daily


def build_database(force: bool = False) -> Path:
    """Create data/hotel_dss.db from the CSV (only once unless force=True)."""
    if DB_PATH.exists() and not force:
        return DB_PATH
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {CSV_PATH}. See README.txt for the download link.")
    raw = pd.read_csv(CSV_PATH)
    bookings = _clean(raw)
    daily = _expand_nights(bookings)
    with sqlite3.connect(DB_PATH) as con:
        bookings.to_sql("bookings", con, if_exists="replace", index=False)
        daily.to_sql("daily_demand", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_b ON bookings(hotel, month)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_d ON daily_demand(hotel, month)")
        con.execute("""CREATE TABLE IF NOT EXISTS scenarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT, saved_at TEXT, name TEXT,
            hotel TEXT, months TEXT, params_json TEXT, result_json TEXT)""")
    return DB_PATH


def _query(sql: str, params: tuple = ()) -> pd.DataFrame:
    build_database()
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(sql, con, params=params)


def _in_clause(values: list[str]) -> str:
    return ",".join("?" * len(values))


# ---------------------------------------------------------------------------
# Parameter estimation (queries used by the model base)
# ---------------------------------------------------------------------------
def dataset_overview() -> pd.DataFrame:
    return _query("""SELECT hotel, segment, COUNT(*) AS bookings,
                     ROUND(AVG(adr),2) AS avg_adr,
                     ROUND(AVG(is_cancel),3) AS cancel_rate,
                     ROUND(AVG(is_noshow),3) AS noshow_rate,
                     ROUND(AVG(lead_time),1) AS avg_lead_time
                     FROM bookings GROUP BY hotel, segment ORDER BY hotel, bookings DESC""")


def _night_filter(hotel: str, months: list[str], peak_share: float | None) -> list[str]:
    """Return the stay dates to analyse: all nights, or only the busiest `peak_share` of nights."""
    s = nightly_series(hotel, months)
    s = s[s["requested"] > 0]
    if peak_share:
        s = s[s["requested"] >= s["requested"].quantile(1 - peak_share)]
    return s["stay_date"].tolist()


def segment_parameters(hotel: str, months: list[str],
                       peak_share: float | None = 0.2) -> list[SegmentParams]:
    """Estimate per-segment ADR, cancellation, no-show and nightly demand.

    peak_share=0.2 -> demand is measured on the busiest 20% of nights in the selected
    months (the nights on which the overbooking decision actually matters).
    """
    m = months or MONTHS
    bk = _query(f"""SELECT segment, COUNT(*) AS n, AVG(adr) AS adr,
                    AVG(is_cancel) AS c, AVG(is_noshow) AS ns
                    FROM bookings WHERE hotel=? AND month IN ({_in_clause(m)})
                    GROUP BY segment""", (hotel, *m)).set_index("segment")
    dd = _query(f"""SELECT segment, stay_date, requested FROM daily_demand
                    WHERE hotel=? AND month IN ({_in_clause(m)})""", (hotel, *m))
    nights = set(_night_filter(hotel, months, peak_share))
    dd = dd[dd["stay_date"].isin(nights)]
    demand = dd.groupby("segment")["requested"].sum() / max(len(nights), 1)
    out = []
    for s in SEGMENTS:
        if s not in bk.index:
            continue
        out.append(SegmentParams(
            segment=s, adr=float(bk.at[s, "adr"]), cancel_rate=float(bk.at[s, "c"]),
            noshow_rate=float(bk.at[s, "ns"]), demand=float(demand.get(s, 0.0)),
            bookings=int(bk.at[s, "n"])))
    return out


def estimate_capacity(hotel: str) -> int:
    """Empirical capacity = highest number of rooms ever occupied on one night.

    Nightly occupancy in the data plateaus at this value on sold-out nights
    (City Hotel ~225, Resort Hotel ~184), which reveals the physical room count.
    """
    dd = _query("""SELECT stay_date, SUM(occupied) AS occ FROM daily_demand
                   WHERE hotel=? GROUP BY stay_date""", (hotel,))
    return int(dd["occ"].max())


def nightly_series(hotel: str, months: list[str]) -> pd.DataFrame:
    m = months or MONTHS
    return _query(f"""SELECT stay_date, SUM(requested) AS requested,
                      SUM(occupied) AS occupied, SUM(cancelled) AS cancelled
                      FROM daily_demand WHERE hotel=? AND month IN ({_in_clause(m)})
                      GROUP BY stay_date ORDER BY stay_date""", (hotel, *m))


def _bin_states(values: pd.Series) -> tuple[dict, dict]:
    """Split an empirical distribution into Low (bottom 25%), Base (middle 50%) and High
    (top 25%) observations. Multiplier = mean of the bin / mean of the Base bin (so that
    Base = 1.0 = the forecast used by the LP); probability = observed share of the bin.
    Both are measured from the data, not assumed."""
    v = values.dropna().to_numpy()
    lo, hi = np.percentile(v, [25, 75])
    bins = {"Low": v[v < lo], "Base": v[(v >= lo) & (v <= hi)], "High": v[v > hi]}
    mean = bins["Base"].mean()
    mult = {k: round(float(x.mean() / mean), 3) for k, x in bins.items()}
    prob = {k: round(len(x) / len(v), 3) for k, x in bins.items()}
    return mult, prob


def _scenario_data(hotel: str, months: list[str]) -> dict:
    s = nightly_series(hotel, months)
    s["stay_date"] = pd.to_datetime(s["stay_date"])
    s = s[s["requested"] > 0]
    d_mult, d_prob = _bin_states(s["requested"])          # nightly demand variability
    wk = s.groupby(pd.Grouper(key="stay_date", freq="W")).sum(numeric_only=True)
    wk = wk[wk["requested"] > 50]
    c_mult, c_prob = _bin_states(wk["cancelled"] / wk["requested"])   # weekly cancellation rate
    return {"mult": {"demand": d_mult, "cancel": c_mult},
            "prob": {"demand": d_prob, "cancel": c_prob},
            "n": {"nights": int(len(s)), "weeks": int(len(wk))}}


def scenario_multipliers(hotel: str, months: list[str]) -> dict:
    """Low / Base / High multipliers measured from the data (see _bin_states)."""
    return _scenario_data(hotel, months)["mult"]


def scenario_probabilities(hotel: str, months: list[str]) -> dict:
    """Empirical probabilities of the Low / Base / High states (observed shares)."""
    return _scenario_data(hotel, months)["prob"]


def walk_cost_estimate(hotel: str, months: list[str]) -> dict:
    """Cost of walking one guest, built only from observed room rates:
    refund   = mean ADR of the hotel in the season (revenue given back to the guest)
    relocate = 90th percentile ADR in the season (last-minute room at another hotel
               on a high-demand night, proxied by the top rates of the same market)."""
    m = months or MONTHS
    b = _query(f"SELECT adr FROM bookings WHERE hotel=? AND month IN ({_in_clause(m)})", (hotel, *m))
    refund, relocate = float(b["adr"].mean()), float(np.percentile(b["adr"], 90))
    return {"refund": round(refund, 2), "relocate": round(relocate, 2), "total": round(refund + relocate, 2)}


# ---------------------------------------------------------------------------
# Scenario repository
# ---------------------------------------------------------------------------
def save_scenario(name: str, hotel: str, months: list[str], params: dict, result: dict) -> None:
    import json
    build_database()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS scenarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT, saved_at TEXT, name TEXT,
            hotel TEXT, months TEXT, params_json TEXT, result_json TEXT)""")
        con.execute("INSERT INTO scenarios(saved_at,name,hotel,months,params_json,result_json) "
                    "VALUES (?,?,?,?,?,?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M"), name, hotel,
                     ", ".join(months), json.dumps(params), json.dumps(result)))


def load_scenarios() -> pd.DataFrame:
    build_database()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS scenarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT, saved_at TEXT, name TEXT,
            hotel TEXT, months TEXT, params_json TEXT, result_json TEXT)""")
        return pd.read_sql_query("SELECT * FROM scenarios ORDER BY id DESC", con)


def params_to_dict(params: list[SegmentParams]) -> list[dict]:
    return [asdict(p) | {"show_rate": p.show_rate} for p in params]
