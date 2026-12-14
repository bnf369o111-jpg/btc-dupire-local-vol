"""Fetch and load snapshots of Deribit BTC option and future quotes.

Deribit BTC options are *inverse*: premiums are quoted in BTC and settle in BTC.
With F the forward of the option's expiry, the undiscounted USD value is
    c_usd = price_btc * F,
so after this conversion standard Black-76 on the forward applies (no rates needed).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

API = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
YEAR = 365.0 * 24 * 3600


def fetch_snapshot(out_dir: str | Path, timeout: float = 20.0) -> Path:
    """Download option + future book summaries and save them as one JSON snapshot."""
    out = {}
    for kind in ("option", "future"):
        r = requests.get(API, params={"currency": "BTC", "kind": kind}, timeout=timeout)
        r.raise_for_status()
        out[kind] = r.json()["result"]
    ts = max(q["creation_timestamp"] for q in out["option"])
    out["valuation_ms"] = ts
    stamp = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y%m%dT%H%MZ")
    path = Path(out_dir) / f"deribit_btc_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return path


def latest_snapshot(snap_dir: str | Path) -> Path:
    files = sorted(Path(snap_dir).glob("deribit_btc_*.json"))
    if not files:
        raise FileNotFoundError(f"no snapshots in {snap_dir}")
    return files[-1]


def load_snapshot(path: str | Path):
    """Return (options DataFrame, futures DataFrame, valuation time as UTC Timestamp)."""
    raw = json.loads(Path(path).read_text())
    val = pd.Timestamp(raw["valuation_ms"], unit="ms", tz="UTC")
    opt = pd.DataFrame(raw["option"])
    parts = opt["instrument_name"].str.split("-", expand=True)
    opt["expiry"] = pd.to_datetime(parts[1], format="%d%b%y").dt.tz_localize("UTC") + pd.Timedelta(hours=8)
    opt["strike"] = parts[2].astype(float)
    opt["is_call"] = parts[3].eq("C")
    opt["T"] = (opt["expiry"] - val).dt.total_seconds() / YEAR
    fut = pd.DataFrame(raw["future"])
    fut = fut[fut.instrument_name != "BTC-PERPETUAL"].copy()
    fut["expiry"] = pd.to_datetime(fut.instrument_name.str.split("-").str[1], format="%d%b%y").dt.tz_localize("UTC") + pd.Timedelta(hours=8)
    fut["mid"] = 0.5 * (fut.bid_price + fut.ask_price)
    return opt, fut, val

