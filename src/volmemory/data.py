"""Read and document real daily S&P 500 observations; never substitute simulated data.

Original implementation assisted by OpenAI tools, 2026-12-08.
Data source: https://fred.stlouisfed.org/series/SP500
The FRED series is a price index at the close, not a total-return investment.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


FRED_SERIES_URL = "https://fred.stlouisfed.org/series/SP500"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
MISSING_VALUES = {"", ".", "NA", "N/A", "NaN", "nan", "null", "None"}


def _column(columns: list[str], aliases: set[str], description: str) -> str:
    matches = [column for column in columns if column.casefold() in aliases]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {description} column; found {matches}.")
    return matches[0]


def read_sp500(path: str | Path) -> pd.DataFrame:
    """Return date, close, log_return; preserve the first undefined return as NaN.

    Accepted FRED headers include DATE/VALUE and observation_date/SP500.
    Missing holiday observations are removed *before* returns are calculated.
    Duplicate or unordered dates and invalid prices are errors, never repaired
    by sorting, deduplication, forward filling, or synthetic substitution.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Real SP500 CSV is required: {source}")
    raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [str(column).strip() for column in raw.columns]
    date_column = _column(list(raw.columns), {"date", "observation_date"}, "date")
    close_column = _column(list(raw.columns), {"value", "sp500", "close"}, "price")
    try:
        dates = pd.to_datetime(raw[date_column].str.strip(), format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("SP500 dates must be valid ISO dates (YYYY-MM-DD).") from exc
    if dates.isna().any():
        raise ValueError("SP500 data contain missing dates.")
    if dates.duplicated().any():
        duplicate = dates[dates.duplicated()].iloc[0].date().isoformat()
        raise ValueError(f"SP500 dates must be unique; duplicate {duplicate}.")
    if not dates.is_monotonic_increasing:
        raise ValueError("SP500 observations must be in chronological order.")

    values = raw[close_column].str.strip()
    keep = ~values.isin(MISSING_VALUES)
    try:
        closes = pd.to_numeric(values[keep], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("SP500 contains a nonnumeric, nonmissing closing value.") from exc
    if len(closes) < 2:
        raise ValueError("At least two nonmissing real closing values are required.")
    if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise ValueError("All nonmissing SP500 closing values must be finite and positive.")
    frame = pd.DataFrame({"date": dates[keep].to_numpy(), "close": closes})
    frame["log_return"] = np.log(frame["close"]).diff()
    frame.attrs.update(
        source_path=str(source.resolve()),
        source_rows=int(len(raw)),
        missing_rows_removed=int((~keep).sum()),
        return_convention="log(close_t / close_previous_observed_trading_day)",
    )
    return frame


def split_sp500(
    frame: pd.DataFrame,
    train_start: str = "2017-01-01",
    train_end: str = "2022-12-31",
    validation_start: str = "2023-01-01",
    validation_end: str = "2025-12-31",
) -> dict[str, pd.DataFrame]:
    """Split already computed returns, retaining the cross-boundary validation return."""
    if not {"date", "close", "log_return"}.issubset(frame.columns):
        raise ValueError("split_sp500 expects the output of read_sp500.")
    a, b, c, d = map(pd.Timestamp, (train_start, train_end, validation_start, validation_end))
    if not a <= b < c <= d:
        raise ValueError("Training and validation periods must be ordered and nonoverlapping.")
    result = {}
    for name, start, end in (("train", a, b), ("validation", c, d)):
        part = frame.loc[frame["date"].between(start, end)].copy().reset_index(drop=True)
        if part.empty or not part["log_return"].notna().any():
            raise ValueError(f"No usable real returns in the requested {name} period.")
        result[name] = part
    return result


def write_data_metadata(
    path: str | Path,
    source_url: str = FRED_SERIES_URL,
    downloaded_at: str | None = None,
    requested_start: str | None = None,
    requested_end: str | None = None,
) -> dict:
    """Hash the actual raw file and save <stem>.metadata.json beside it.

    ``downloaded_at`` should be supplied for an existing download; when absent,
    the recorded timestamp is explicitly the metadata creation time, not an
    invented earlier download time.
    """
    source = Path(path)
    frame = read_sp500(source)
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "schema_version": 1,
        "series": "SP500",
        "provider": "S&P Dow Jones Indices LLC via FRED",
        "source_url": source_url,
        "series_url": FRED_SERIES_URL,
        "downloaded_at": downloaded_at,
        "metadata_created_at": now,
        "requested_start": requested_start,
        "requested_end": requested_end,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "bytes": source.stat().st_size,
        "raw_rows": frame.attrs["source_rows"],
        "usable_price_rows": len(frame),
        "usable_return_rows": int(frame["log_return"].notna().sum()),
        "missing_rows_removed": frame.attrs["missing_rows_removed"],
        "first_observed_date": frame["date"].iloc[0].date().isoformat(),
        "last_observed_date": frame["date"].iloc[-1].date().isoformat(),
        "units": "Daily closing price index; dividends excluded",
        "return_convention": frame.attrs["return_convention"],
        "source_file": source.name,
    }
    destination = source.with_suffix(".metadata.json")
    destination.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def fetch_sp500(
    dest: str | Path,
    start: str = "2017-01-01",
    end: str = "2025-12-31",
    timeout: float = 30.0,
) -> dict:
    """Explicitly download real FRED data with standard TLS certificate validation.

    This function is not called on import or on a missing-file read. Network
    access must be authorized by the caller. A failed request raises; there is
    no synthetic fallback. An existing destination survives failed validation.
    """
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("Download start must not follow end.")
    query = urlencode({"id": "SP500", "cosd": first.date().isoformat(), "coed": last.date().isoformat()})
    url = f"{FRED_CSV_URL}?{query}"
    request = Request(url, headers={"User-Agent": "volatility-memory-academic-project/0.1"})
    # urllib's default HTTPS handler validates both the certificate and hostname.
    with urlopen(request, timeout=timeout) as response:
        content = response.read()
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".csv", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
        frame = read_sp500(temporary_path)
        if not frame["date"].between(first, last).any():
            raise ValueError("FRED response contains no observations in the requested period.")
        temporary_path.replace(destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return write_data_metadata(destination, url, datetime.now(timezone.utc).isoformat(), start, end)
