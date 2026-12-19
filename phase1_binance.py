#!/usr/bin/env python3
"""Acquire and validate Binance USDⓈ-M 1-minute historical klines."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import pyarrow as pa
import pyarrow.parquet as pq
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


START = datetime(2026, 6, 1, tzinfo=timezone.utc)
END = datetime(2026, 12, 1, tzinfo=timezone.utc)
MONTHS = tuple(f"2026-{month:02d}" for month in range(6, 12))
ONE_MINUTE_MS = 60_000
CONVERSION_VERSION = 2
ARCHIVE_BASE = "https://data.binance.vision"
EXCHANGE_INFO_SNAPSHOT = "reference/binance_usdm_exchange_info_inventory_2026-12-17.csv"
ARCHIVE_INDEX_SNAPSHOT = "reference/binance_usdm_archive_index_2026-06_2026-11.json"
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume", "ignore",
]
NUMERIC_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]
FLOAT_COLUMNS = [
    "open", "high", "low", "close", "volume", "quote_asset_volume",
    "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume",
]
VOLUME_COLUMNS = [
    "volume", "quote_asset_volume", "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]
ARCHIVE_KEY_RE = re.compile(
    r"^data/futures/um/monthly/klines/(?P<symbol>[^/]+)/1m/"
    r"(?P<filename>[^/]+)-1m-(?P<month>2026-(?:06|07|08|09|10|11))\.zip(?P<checksum>\.CHECKSUM)?$"
)
CHECKSUM_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
DELIVERY_SYMBOL_RE = re.compile(r"^([A-Z0-9]+USDT)_\d{6}$")
HISTORICAL_VERIFIED = {
    "AERGOUSDT": {
        "symbol": "AERGOUSDT",
        "quoteAsset": "USDT",
        "contractType": "PERPETUAL",
        "status": "DELISTED",
        "onboardDate": int(datetime(2025, 4, 16, 11, tzinfo=timezone.utc).timestamp() * 1000),
        "deliveryDate": int(datetime(2026, 7, 24, 6, 30, tzinfo=timezone.utc).timestamp() * 1000),
        "historical_source": (
            "Binance launch notice https://www.binance.com/en/support/announcement/detail/82f730b7ef444a38b323ab7a2e56b757; "
            "Binance delisting notice https://www.binance.com/en-IN/support/announcement/detail/f0e3fc835b9545759e4279c64b200389"
        ),
    },
}


class DownloadError(RuntimeError):
    pass


class UnavailableArchive(DownloadError):
    pass


class RateLimiter:
    """A shared minimum interval between outgoing HTTP requests."""

    def __init__(self, interval_seconds: float = 0.15) -> None:
        self.interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._next_request = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_request - now)
            self._next_request = max(now, self._next_request) + self.interval_seconds
        if delay:
            time.sleep(delay)


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(("GET",)),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "phase1-binance-historical-data/1.0"})
    return session


def utc_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def month_bounds(month: str) -> tuple[int, int]:
    start = datetime.strptime(month + "-01", "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if month.endswith("12"):
        next_month = datetime(start.year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_month = datetime(start.year, start.month + 1, 1, tzinfo=timezone.utc)
    return utc_ms(start), utc_ms(next_month)


def expected_bounds(month: str, onboard_ms: int, delivery_ms: int) -> tuple[int, int, int]:
    month_start, month_end = month_bounds(month)
    expected_start = max(month_start, onboard_ms, utc_ms(START))
    expected_end = min(month_end, delivery_ms, utc_ms(END))
    first_open = ((expected_start + ONE_MINUTE_MS - 1) // ONE_MINUTE_MS) * ONE_MINUTE_MS
    expected_count = max(0, (expected_end - first_open + ONE_MINUTE_MS - 1) // ONE_MINUTE_MS)
    return first_open, expected_end, expected_count


def _snapshot_timestamp_ms(value: str, default: int) -> int:
    if not value.strip():
        return default
    timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return utc_ms(timestamp)


def load_exchange_info_snapshot(path: Path) -> dict[str, dict[str, Any]]:
    """Load the pinned official symbol/date inventory for the fixed 2026 study."""
    if not path.is_file():
        raise DownloadError(
            f"Required metadata snapshot is missing: {path}. Pull the latest repository revision; "
            "Phase 1 no longer depends on the live Binance Futures exchangeInfo API."
        )
    info: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "symbol", "source", "classification", "quote_asset", "contract_type",
            "exchange_status", "onboard_time_utc", "delivery_time_utc",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise DownloadError(f"Metadata snapshot has an unexpected schema: {path}")
        for row in reader:
            symbol = (row.get("symbol") or "").strip()
            source = (row.get("source") or "").strip()
            classification = (row.get("classification") or "").strip()
            if not symbol or classification.startswith("unresolved_"):
                continue
            # Keep AERGOUSDT on the separate official-notice path below. Its
            # delisting history is not represented by live exchangeInfo.
            if symbol in HISTORICAL_VERIFIED and not source.startswith("Binance fapi exchangeInfo"):
                continue
            if not source.startswith("Binance fapi exchangeInfo"):
                continue
            if symbol in info:
                raise DownloadError(f"Duplicate symbol in metadata snapshot: {symbol}")
            info[symbol] = {
                "symbol": symbol,
                "quoteAsset": (row.get("quote_asset") or "").strip(),
                "contractType": (row.get("contract_type") or "").strip(),
                "status": (row.get("exchange_status") or "").strip(),
                "onboardDate": _snapshot_timestamp_ms(row.get("onboard_time_utc") or "", 0),
                "deliveryDate": _snapshot_timestamp_ms(row.get("delivery_time_utc") or "", 2**63 - 1),
                "_metadata_source": "Bundled Binance USD-M exchangeInfo inventory snapshot (2026-12-17)",
                "_metadata_verification": "official exchangeInfo fields captured on 2026-12-17 and pinned for the June-November 2026 archive study",
                "_metadata_snapshot": True,
            }
    if len(info) < 100:
        raise DownloadError(f"Metadata snapshot is incomplete ({len(info)} symbols): {path}")
    return info


def load_archive_index(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load a validated Binance Data Vision key/size index for the fixed study."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DownloadError(f"Could not read Binance archive index {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise DownloadError(f"Binance archive index must contain a list: {path}")
    objects: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in payload:
        if not isinstance(item, dict):
            raise DownloadError(f"Invalid record in Binance archive index: {path}")
        key = str(item.get("key", ""))
        match = ARCHIVE_KEY_RE.fullmatch(key)
        if not match:
            raise DownloadError(f"Invalid 2026 USD-M archive key in {path}: {key!r}")
        symbol, month = match.group("symbol"), match.group("month")
        kind = "checksum" if match.group("checksum") else "archive"
        size = item.get("size")
        if item.get("symbol") != symbol or item.get("month") != month or item.get("kind") != kind:
            raise DownloadError(f"Archive index metadata does not match its key: {key}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise DownloadError(f"Archive index has an invalid object size: {key}")
        if (symbol, month, kind) in objects:
            raise DownloadError(f"Duplicate object in Binance archive index: {key}")
        objects[(symbol, month, kind)] = {**item, "symbol": symbol, "month": month, "kind": kind, "size": size}
    archives = sum(kind == "archive" for _symbol, _month, kind in objects)
    checksums = sum(kind == "checksum" for _symbol, _month, kind in objects)
    if archives < 1000 or checksums < 1000:
        raise DownloadError(f"Binance archive index is incomplete ({archives} archives, {checksums} checksums): {path}")
    archive_pairs = {(symbol, month) for symbol, month, kind in objects if kind == "archive"}
    checksum_pairs = {(symbol, month) for symbol, month, kind in objects if kind == "checksum"}
    if archive_pairs != checksum_pairs:
        raise DownloadError(
            f"Binance archive index has unpaired ZIP/CHECKSUM objects "
            f"({len(archive_pairs - checksum_pairs)} missing checksums, "
            f"{len(checksum_pairs - archive_pairs)} orphan checksums): {path}"
        )
    return objects


def build_inventory(
    info: dict[str, dict[str, Any]],
    objects: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    archive_symbols = {symbol for symbol, month, kind in objects if kind == "archive"}
    current_usdt_symbols = {
        symbol for symbol, item in info.items()
        if item.get("quoteAsset") == "USDT"
    }
    symbols = sorted(archive_symbols | current_usdt_symbols)
    rows: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for symbol in symbols:
        historical_only = symbol not in info and symbol in HISTORICAL_VERIFIED
        item = info.get(symbol) or HISTORICAL_VERIFIED.get(symbol)
        months = sorted(month for sym, month, kind in objects if sym == symbol and kind == "archive")
        if item:
            quote_asset = item.get("quoteAsset", "")
            contract_type = item.get("contractType", "")
            onboard_ms = int(item.get("onboardDate") or 0)
            delivery_ms = int(item.get("deliveryDate") or 2**63 - 1)
            intersects = onboard_ms < utc_ms(END) and delivery_ms > utc_ms(START)
            if historical_only and quote_asset == "USDT" and contract_type == "PERPETUAL" and intersects:
                classification = "verified_usdt_perpetual_historical_official_notices"
                eligible = True
                source = f"Binance Data Vision archive; {item['historical_source']}"
                verification = "historical quote asset, perpetual type, listing, and delisting dates verified from official Binance notices"
            elif historical_only:
                classification = "verified_usdt_perpetual_historical_outside_period"
                eligible = False
                source = f"Binance Data Vision archive; {item['historical_source']}"
                verification = "official historical listing/delisting notices place this contract outside the requested period"
            elif quote_asset == "USDT" and contract_type == "PERPETUAL" and intersects:
                classification = (
                    "verified_usdt_perpetual_metadata_snapshot"
                    if item.get("_metadata_snapshot")
                    else "verified_usdt_perpetual_current_metadata"
                )
                eligible = True
                source = item.get("_metadata_source", "Binance fapi exchangeInfo") + ("; Binance Data Vision archive" if months else "")
                verification = item.get("_metadata_verification", "verified from current official exchange metadata")
            elif quote_asset == "USDT" and contract_type == "PERPETUAL":
                classification = (
                    "verified_usdt_perpetual_snapshot_outside_period"
                    if item.get("_metadata_snapshot")
                    else "verified_usdt_perpetual_outside_period"
                )
                eligible = False
                source = item.get("_metadata_source", "Binance fapi exchangeInfo") + ("; Binance Data Vision archive" if months else "")
                verification = item.get("_metadata_verification", "verified from current official exchange metadata")
            elif quote_asset == "USDT":
                classification = f"verified_usdt_{(contract_type or 'other').lower()}_excluded"
                eligible = False
                source = item.get("_metadata_source", "Binance fapi exchangeInfo") + ("; Binance Data Vision archive" if months else "")
                verification = item.get("_metadata_verification", "verified from current official exchange metadata")
            else:
                classification = f"verified_{quote_asset or 'unknown_quote'}_{(contract_type or 'other').lower()}_excluded"
                eligible = False
                source = item.get("_metadata_source", "Binance fapi exchangeInfo") + ("; Binance Data Vision archive" if months else "")
                verification = item.get("_metadata_verification", "verified from current official exchange metadata")
        else:
            quote_asset = ""
            contract_type = ""
            onboard_ms = None
            delivery_ms = None
            intersects = bool(months)
            eligible = False
            if symbol == "BTCSTUSDT":
                classification = "unresolved_historical_archive_conflicts_with_delisting_record"
                verification = (
                    "Binance's official notice says BTCST/USDT Futures was delisted in 2021, but a 2026 archive key exists; "
                    "the 2026 instrument identity cannot be verified. "
                    "https://www.binance.com/en/support/announcement/detail/2c08ba9e1a1b409fb6a4a2cb2f5ed58b"
                )
                source = "Binance Data Vision USD-M archive; Binance 2021 settlement/delisting notice"
                unresolved.append({
                    "symbol": symbol, "archive_months": ",".join(months),
                    "archive_source": source, "reason": verification,
                })
            elif symbol in {"AERGOUSDTSETTLED", "AERGOUSDTSETTLEDSETTLED"}:
                classification = "unresolved_historical_settled_archive_alias"
                verification = (
                    "Binance confirms the AERGOUSDT perpetual contract settled on 2026-07-24, but the archive symbol "
                    f"{symbol} cannot be verified as the same instrument without a documented alias. "
                    + HISTORICAL_VERIFIED["AERGOUSDT"]["historical_source"]
                )
                source = "Binance Data Vision USD-M archive; Binance AERGOUSDT launch/delisting notices"
                unresolved.append({
                    "symbol": symbol, "archive_months": ",".join(months),
                    "archive_source": source, "reason": verification,
                })
            elif DELIVERY_SYMBOL_RE.match(symbol):
                classification = "delivery_contract_excluded_by_documented_symbol_format"
                verification = "symbol format indicates a dated delivery contract; excluded from perpetual dataset"
                source = "Binance Data Vision USD-M archive"
            elif symbol.endswith("USDT"):
                classification = "unresolved_historical_contract_type"
                verification = "archive symbol is present, but the pinned exchange metadata snapshot has no historical contract record"
                source = "Binance Data Vision USD-M monthly 1m kline archive"
                unresolved.append({
                    "symbol": symbol,
                    "archive_months": ",".join(months),
                    "archive_source": source,
                    "reason": verification,
                })
            else:
                classification = "unresolved_historical_identity_or_quote_asset"
                verification = "archive symbol is present, but the pinned exchange metadata snapshot has no historical contract record"
                source = "Binance Data Vision USD-M monthly 1m kline archive"
                unresolved.append({
                    "symbol": symbol,
                    "archive_months": ",".join(months),
                    "archive_source": source,
                    "reason": verification,
                })
        rows.append({
            "symbol": symbol,
            "source": source,
            "classification": classification,
            "eligible_for_download": eligible,
            "quote_asset": quote_asset,
            "contract_type": contract_type,
            "exchange_status": item.get("status", "") if item else "",
            "onboard_time_utc": pd.to_datetime(onboard_ms, unit="ms", utc=True).isoformat() if onboard_ms else "",
            "delivery_time_utc": pd.to_datetime(delivery_ms, unit="ms", utc=True).isoformat() if item and delivery_ms < 2**63 - 1 else "",
            "archive_months_found": ",".join(months),
            "verification_notes": verification,
        })
    return rows, unresolved


@dataclass(frozen=True)
class ArchiveTask:
    symbol: str
    month: str
    archive_url: str
    checksum_url: str
    archive_path: str
    checksum_path: str
    expected_size: int | None
    expected_checksum_size: int | None
    expected_start_ms: int
    expected_end_ms: int
    expected_rows: int
    available: bool


def build_tasks(
    root: Path,
    info: dict[str, dict[str, Any]],
    objects: dict[tuple[str, str, str], dict[str, Any]],
) -> list[ArchiveTask]:
    tasks: list[ArchiveTask] = []
    task_info = dict(info)
    for symbol, item in HISTORICAL_VERIFIED.items():
        task_info.setdefault(symbol, item)
    for symbol, item in sorted(task_info.items()):
        if item.get("quoteAsset") != "USDT" or item.get("contractType") != "PERPETUAL":
            continue
        onboard_ms = int(item.get("onboardDate") or 0)
        delivery_ms = int(item.get("deliveryDate") or 2**63 - 1)
        if onboard_ms >= utc_ms(END) or delivery_ms <= utc_ms(START):
            continue
        for month in MONTHS:
            expected_start, expected_end, expected_rows = expected_bounds(month, onboard_ms, delivery_ms)
            if expected_rows <= 0:
                continue
            archive_obj = objects.get((symbol, month, "archive"))
            checksum_obj = objects.get((symbol, month, "checksum"))
            key = archive_obj["key"] if archive_obj else f"data/futures/um/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
            checksum_key = checksum_obj["key"] if checksum_obj else key + ".CHECKSUM"
            archive_dir = root / "data/raw/binance_usdm/archives" / symbol / "1m"
            tasks.append(ArchiveTask(
                symbol=symbol,
                month=month,
                archive_url=f"{ARCHIVE_BASE}/{quote(key, safe='/')}",
                checksum_url=f"{ARCHIVE_BASE}/{quote(checksum_key, safe='/')}",
                archive_path=str(archive_dir / Path(key).name),
                checksum_path=str(archive_dir / Path(checksum_key).name),
                expected_size=archive_obj["size"] if archive_obj else None,
                expected_checksum_size=checksum_obj["size"] if checksum_obj else None,
                expected_start_ms=expected_start,
                expected_end_ms=expected_end,
                expected_rows=expected_rows,
                available=archive_obj is not None,
            ))
    return tasks


def parse_checksum(path: Path, expected_filename: str | None = None) -> str:
    content = path.read_text(encoding="utf-8").strip()
    match = CHECKSUM_RE.match(content)
    if not match:
        raise DownloadError(f"Invalid SHA-256 checksum file: {path}")
    digest, filename = match.groups()
    if expected_filename and Path(filename).name != expected_filename:
        raise DownloadError(f"Checksum file {path} refers to {filename}, expected {expected_filename}")
    return digest.lower()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_zip(path: Path) -> tuple[bool, str]:
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            if bad_member:
                return False, f"CRC failure in ZIP member {bad_member}"
            csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(csv_members) != 1:
                return False, f"expected one CSV in archive, found {len(csv_members)}"
            if archive.getinfo(csv_members[0]).file_size == 0:
                return False, "unexpected empty CSV in archive"
        return True, ""
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        return False, f"invalid ZIP: {exc}"


def is_kline_header(values: Iterable[Any]) -> bool:
    normalized = [str(value).strip().lower().replace(" ", "_") for value in values]
    if len(normalized) != 12:
        return False
    allowed = [
        {"open_time"}, {"open"}, {"high"}, {"low"}, {"close"}, {"volume"},
        {"close_time"}, {"quote_volume", "quote_asset_volume"},
        {"count", "number_of_trades"},
        {"taker_buy_volume", "taker_buy_base_asset_volume"},
        {"taker_buy_quote_volume", "taker_buy_quote_asset_volume"}, {"ignore"},
    ]
    return all(value in accepted for value, accepted in zip(normalized, allowed))


def download_file(
    url: str,
    destination: Path,
    expected_size: int | None = None,
    session: requests.Session | None = None,
    limiter: RateLimiter | None = None,
    max_attempts: int = 5,
    chunk_size: int = 1024 * 1024,
    backoff: float = 0.5,
) -> Path:
    """Download to destination atomically, resuming an interrupted .part file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(destination) + ".part")
    session = session or make_session()
    limiter = limiter or RateLimiter(0.0)
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        response = None
        try:
            limiter.wait()
            response = session.get(url, headers=headers, stream=True, timeout=(20, 120))
            if response.status_code == 404:
                raise UnavailableArchive(f"HTTP 404 for {url}")
            if response.status_code == 416:
                response.close()
                if expected_size is not None and offset == expected_size and partial.stat().st_size == expected_size:
                    os.replace(partial, destination)
                    return destination
                partial.unlink(missing_ok=True)
                raise DownloadError(f"HTTP 416 at unexpected partial size for {url}; restarting from byte zero")
            if response.status_code >= 400:
                response.raise_for_status()
            append = False
            if offset and response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    response.close()
                    partial.unlink(missing_ok=True)
                    raise DownloadError(f"Server returned an invalid resume range for {url}: {content_range}")
                append = True
            mode = "ab" if append else "wb"
            with partial.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            response.close()
            response = None
            size = partial.stat().st_size
            if expected_size is not None and size != expected_size:
                raise DownloadError(f"Size mismatch for {url}: received {size}, expected {expected_size}")
            os.replace(partial, destination)
            return destination
        except UnavailableArchive:
            if response is not None:
                response.close()
            raise
        except Exception as exc:
            if response is not None:
                response.close()
            last_error = exc
            if attempt + 1 < max_attempts:
                time.sleep(backoff * (2**attempt))
    raise DownloadError(f"Failed after {max_attempts} attempts for {url}: {last_error}") from last_error


class ManifestDB:
    """Small SQLite progress store; the CSV manifest is exported at completion."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.connection:
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS manifest (
                    symbol TEXT NOT NULL, month TEXT NOT NULL,
                    archive_url TEXT NOT NULL, archive_path TEXT NOT NULL,
                    expected_size INTEGER, expected_rows INTEGER NOT NULL,
                    expected_start_ms INTEGER NOT NULL, expected_end_ms INTEGER NOT NULL,
                    available INTEGER NOT NULL, download_status TEXT NOT NULL DEFAULT 'planned',
                    checksum_status TEXT NOT NULL DEFAULT 'pending', zip_status TEXT NOT NULL DEFAULT 'pending',
                    conversion_status TEXT NOT NULL DEFAULT 'pending', sha256 TEXT NOT NULL DEFAULT '',
                    actual_size INTEGER, total_rows INTEGER, parquet_rows INTEGER,
                    quality_json TEXT NOT NULL DEFAULT '{}', error TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(symbol, month)
                )
            """)

    def update(self, symbol: str, month: str, **values: Any) -> None:
        values["updated_at"] = datetime.now(timezone.utc).isoformat()
        columns = ", ".join(f"{key} = ?" for key in values)
        params = list(values.values()) + [symbol, month]
        with self.lock, self.connection:
            self.connection.execute(
                f"UPDATE manifest SET {columns} WHERE symbol = ? AND month = ?", params
            )

    def upsert_task(self, task: ArchiveTask) -> None:
        with self.lock, self.connection:
            self.connection.execute("""
                INSERT INTO manifest (
                    symbol, month, archive_url, archive_path, expected_size, expected_rows,
                    expected_start_ms, expected_end_ms, available, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, month) DO UPDATE SET
                    archive_url=excluded.archive_url, archive_path=excluded.archive_path,
                    expected_size=excluded.expected_size, expected_rows=excluded.expected_rows,
                    expected_start_ms=excluded.expected_start_ms, expected_end_ms=excluded.expected_end_ms,
                    available=excluded.available, updated_at=excluded.updated_at
            """, (
                task.symbol, task.month, task.archive_url, task.archive_path, task.expected_size,
                task.expected_rows, task.expected_start_ms, task.expected_end_ms,
                int(task.available), datetime.now(timezone.utc).isoformat(),
            ))

    def rows(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(row) for row in self.connection.execute("SELECT * FROM manifest ORDER BY symbol, month")]

    def close(self) -> None:
        self.connection.close()


def move_to_quarantine(path: Path, quarantine: Path) -> None:
    if not path.exists():
        return
    quarantine.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = quarantine / f"{path.name}.invalid-{stamp}"
    os.replace(path, target)


def verify_local_archive(task: ArchiveTask, archive_path: Path, checksum_path: Path) -> tuple[bool, str, str]:
    try:
        digest_expected = parse_checksum(checksum_path, archive_path.name)
        digest_actual = sha256_file(archive_path)
        if digest_actual != digest_expected:
            return False, digest_actual, "SHA-256 mismatch"
        if task.expected_size is not None and archive_path.stat().st_size != task.expected_size:
            return False, digest_actual, "archive size differs from public archive index"
        ok, message = validate_zip(archive_path)
        if not ok:
            return False, digest_actual, message
        return True, digest_actual, ""
    except Exception as exc:
        return False, "", str(exc)


def download_one(
    task: ArchiveTask,
    db: ManifestDB,
    limiter: RateLimiter,
    root: Path,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    archive_path = Path(task.archive_path)
    checksum_path = Path(task.checksum_path)
    quarantine = root / "data/raw/binance_usdm/quarantine"
    if not task.available:
        db.update(task.symbol, task.month, download_status="unavailable", checksum_status="unavailable", zip_status="unavailable", error="ZIP object absent from Binance public archive index")
        return {"symbol": task.symbol, "month": task.month, "status": "unavailable", "error": "archive object absent from public index"}
    try:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        checksum_is_valid = False
        if checksum_path.exists():
            try:
                if task.expected_checksum_size is None or checksum_path.stat().st_size == task.expected_checksum_size:
                    parse_checksum(checksum_path, archive_path.name)
                    checksum_is_valid = True
                else:
                    raise DownloadError("cached checksum file size differs from archive index")
            except Exception:
                move_to_quarantine(checksum_path, quarantine)
        if not checksum_is_valid:
            checksum_temp = Path(str(checksum_path) + ".download")
            download_file(task.checksum_url, checksum_temp, task.expected_checksum_size, session=session, limiter=limiter)
            parse_checksum(checksum_temp, archive_path.name)
            os.replace(checksum_temp, checksum_path)
        db.update(task.symbol, task.month, checksum_status="downloaded_or_cached", download_status="downloading")
        if archive_path.exists():
            valid, digest, problem = verify_local_archive(task, archive_path, checksum_path)
            if valid:
                db.update(task.symbol, task.month, download_status="verified_existing", checksum_status="verified", zip_status="verified", sha256=digest, actual_size=archive_path.stat().st_size, error="")
                return {"symbol": task.symbol, "month": task.month, "status": "verified_existing", "sha256": digest, "size": archive_path.stat().st_size}
            move_to_quarantine(archive_path, quarantine)
            db.update(task.symbol, task.month, zip_status="invalid_previous_file", error=problem)
        download_temp = Path(str(archive_path) + ".download")
        download_file(task.archive_url, download_temp, task.expected_size, session=session, limiter=limiter)
        expected_digest = parse_checksum(checksum_path, archive_path.name)
        actual_digest = sha256_file(download_temp)
        if expected_digest != actual_digest:
            download_temp.unlink(missing_ok=True)
            raise DownloadError(f"SHA-256 mismatch: expected {expected_digest}, got {actual_digest}")
        ok, problem = validate_zip(download_temp)
        if not ok:
            download_temp.unlink(missing_ok=True)
            raise DownloadError(problem)
        os.replace(download_temp, archive_path)
        size = archive_path.stat().st_size
        db.update(task.symbol, task.month, download_status="downloaded_verified", checksum_status="verified", zip_status="verified", sha256=actual_digest, actual_size=size, error="")
        return {"symbol": task.symbol, "month": task.month, "status": "downloaded_verified", "sha256": actual_digest, "size": size}
    except UnavailableArchive as exc:
        db.update(task.symbol, task.month, download_status="unavailable", checksum_status="unavailable", zip_status="unavailable", error=str(exc))
        return {"symbol": task.symbol, "month": task.month, "status": "unavailable", "error": str(exc)}
    except Exception as exc:
        db.update(task.symbol, task.month, download_status="failed", error=f"{type(exc).__name__}: {exc}")
        return {"symbol": task.symbol, "month": task.month, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _coalesce_missing(missing: np.ndarray) -> list[dict[str, Any]]:
    if len(missing) == 0:
        return []
    groups: list[dict[str, Any]] = []
    start = previous = int(missing[0])
    count = 1
    for value in missing[1:]:
        value = int(value)
        if value == previous + ONE_MINUTE_MS:
            count += 1
        else:
            groups.append({"start_ms": start, "end_ms": previous, "missing_minutes": count})
            start = value
            count = 1
        previous = value
    groups.append({"start_ms": start, "end_ms": previous, "missing_minutes": count})
    return groups


def convert_archive(task: ArchiveTask, archive_path: Path, root: Path, digest: str) -> tuple[Path, dict[str, Any]]:
    out_dir = root / "data/raw/binance_usdm/parquet/klines_1m" / f"symbol={task.symbol}" / "year=2026" / f"month={task.month[-2:]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{task.symbol}-1m-{task.month}.parquet"
    metadata_path = Path(str(output) + ".json")
    quarantine_path = root / "data/raw/binance_usdm/quarantine/parse_issues" / f"{task.symbol}-1m-{task.month}.csv"
    if output.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("source_sha256") == digest and metadata.get("format_version") == CONVERSION_VERSION:
                return output, metadata["quality"]
            if metadata.get("source_sha256") == digest and metadata.get("format_version") != CONVERSION_VERSION:
                quarantine_path.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError):
            pass

    temporary = Path(str(output) + ".tmp")
    temporary.unlink(missing_ok=True)
    quality: dict[str, Any] = {
        "symbol": task.symbol, "month": task.month, "source_sha256": digest,
        "expected_rows": task.expected_rows, "expected_start_utc": pd.to_datetime(task.expected_start_ms, unit="ms", utc=True).isoformat(),
        "expected_end_exclusive_utc": pd.to_datetime(task.expected_end_ms, unit="ms", utc=True).isoformat(),
        "source_records": 0, "header_rows": 0,
        "total_rows": 0, "parquet_rows": 0, "quarantined_rows": 0,
        "invalid_numeric_values": 0, "invalid_timestamp_rows": 0,
        "duplicate_timestamps": 0, "missing_minutes": 0,
        "missing_intervals": [], "invalid_ohlc_rows": 0, "negative_volume_rows": 0,
        "out_of_period_rows": 0, "outside_expected_symbol_range_rows": 0,
        "non_finite_numeric_rows": 0, "misaligned_open_times": 0,
        "invalid_close_time_rows": 0, "empty_archive": False,
        "observed_start_utc": "", "observed_end_utc": "",
    }
    all_open_times: list[int] = []
    quarantine_written = False
    writer: pq.ParquetWriter | None = None
    csv_member = ""
    row_number = 0
    first_record_checked = False
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise DownloadError(f"Expected one CSV member, found {len(members)}")
            csv_member = members[0]
            with archive.open(csv_member) as source:
                chunks = pd.read_csv(
                    source, header=None, names=RAW_COLUMNS, dtype=str, keep_default_na=False,
                    chunksize=100_000, on_bad_lines="error",
                )
                for chunk in chunks:
                    row_number += len(chunk)
                    quality["source_records"] += len(chunk)
                    if chunk.empty:
                        continue
                    if not first_record_checked:
                        first_record_checked = True
                        if is_kline_header(chunk.iloc[0].tolist()):
                            quality["header_rows"] += 1
                            chunk = chunk.iloc[1:].copy()
                    quality["total_rows"] += len(chunk)
                    if chunk.empty:
                        continue
                    numeric: dict[str, pd.Series] = {}
                    bad_mask = pd.Series(False, index=chunk.index)
                    bad_reasons: list[list[str]] = [[] for _ in range(len(chunk))]
                    for column in NUMERIC_COLUMNS:
                        parsed = pd.to_numeric(chunk[column], errors="coerce")
                        invalid = parsed.isna() | chunk[column].eq("")
                        quality["invalid_numeric_values"] += int(invalid.sum())
                        if column in ("open_time", "close_time"):
                            quality["invalid_timestamp_rows"] += int(invalid.sum())
                        bad_mask |= invalid
                        numeric[column] = parsed
                        if invalid.any():
                            for pos in np.flatnonzero(invalid.to_numpy()):
                                bad_reasons[int(pos)].append(f"invalid_{column}")
                    trade_values = numeric["number_of_trades"]
                    non_integer_trades = trade_values.notna() & (trade_values % 1 != 0)
                    quality["invalid_numeric_values"] += int(non_integer_trades.sum())
                    bad_mask |= non_integer_trades
                    for pos in np.flatnonzero(non_integer_trades.to_numpy()):
                        bad_reasons[int(pos)].append("non_integer_number_of_trades")
                    non_finite = pd.Series(False, index=chunk.index)
                    for column in FLOAT_COLUMNS:
                        non_finite |= numeric[column].notna() & ~np.isfinite(numeric[column])
                    quality["non_finite_numeric_rows"] += int(non_finite.sum())
                    quality["invalid_numeric_values"] += int(non_finite.sum())
                    bad_mask |= non_finite
                    for pos in np.flatnonzero(non_finite.to_numpy()):
                        bad_reasons[int(pos)].append("non_finite_numeric_value")
                    if bad_mask.any():
                        quality["quarantined_rows"] += int(bad_mask.sum())
                        bad = chunk.loc[bad_mask].copy()
                        bad.insert(0, "source_row_number", np.arange(row_number - len(chunk) + 1, row_number + 1)[bad_mask.to_numpy()])
                        bad["issue_reasons"] = [";".join(bad_reasons[i]) for i in np.flatnonzero(bad_mask.to_numpy())]
                        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
                        bad.to_csv(quarantine_path, mode="a" if quarantine_written else "w", index=False, header=not quarantine_written)
                        quarantine_written = True
                    valid = chunk.loc[~bad_mask].copy()
                    if valid.empty:
                        continue
                    valid_numeric = {name: values.loc[~bad_mask] for name, values in numeric.items()}
                    open_ms = valid_numeric["open_time"].astype("int64")
                    close_ms = valid_numeric["close_time"].astype("int64")
                    all_open_times.extend(open_ms.tolist())
                    quality["out_of_period_rows"] += int(((open_ms < utc_ms(START)) | (open_ms >= utc_ms(END))).sum())
                    quality["outside_expected_symbol_range_rows"] += int(((open_ms < task.expected_start_ms) | (open_ms >= task.expected_end_ms)).sum())
                    quality["misaligned_open_times"] += int((open_ms % ONE_MINUTE_MS != 0).sum())
                    quality["invalid_close_time_rows"] += int((close_ms != open_ms + 59_999).sum())
                    invalid_ohlc = (
                        (valid_numeric["high"] < valid_numeric["open"])
                        | (valid_numeric["high"] < valid_numeric["close"])
                        | (valid_numeric["low"] > valid_numeric["open"])
                        | (valid_numeric["low"] > valid_numeric["close"])
                    )
                    quality["invalid_ohlc_rows"] += int(invalid_ohlc.sum())
                    negative_volume = pd.Series(False, index=valid.index)
                    for column in VOLUME_COLUMNS:
                        negative_volume |= valid_numeric[column] < 0
                    quality["negative_volume_rows"] += int(negative_volume.sum())
                    out = pd.DataFrame(index=valid.index)
                    out["open_time_ms"] = open_ms.astype("int64")
                    out["open_time_utc"] = pd.to_datetime(open_ms, unit="ms", utc=True)
                    for column in FLOAT_COLUMNS:
                        out[column] = valid_numeric[column].astype("float64")
                    out["close_time_ms"] = close_ms.astype("int64")
                    out["close_time_utc"] = pd.to_datetime(close_ms, unit="ms", utc=True)
                    out["number_of_trades"] = valid_numeric["number_of_trades"].astype("int64")
                    out["ignore"] = valid["ignore"].astype("string")
                    table = pa.Table.from_pandas(
                        out.drop(columns=["open_time_utc", "close_time_utc"]), preserve_index=False
                    )
                    table = table.append_column(
                        "open_time_utc",
                        pa.array(open_ms.to_numpy(dtype=np.int64), type=pa.timestamp("ms", tz="UTC")),
                    )
                    table = table.append_column(
                        "close_time_utc",
                        pa.array(close_ms.to_numpy(dtype=np.int64), type=pa.timestamp("ms", tz="UTC")),
                    )
                    table = table.select([
                        "open_time_ms", "open", "high", "low", "close", "volume",
                        "close_time_ms", "quote_asset_volume", "number_of_trades",
                        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
                        "open_time_utc", "close_time_utc",
                    ])
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                    elif not table.schema.equals(writer.schema, check_metadata=False):
                        raise DownloadError("Parquet schema changed between CSV chunks")
                    writer.write_table(table, row_group_size=100_000)
                    quality["parquet_rows"] += len(out)
        if writer is not None:
            writer.close()
            writer = None
            os.replace(temporary, output)
        else:
            quality["empty_archive"] = True
            temporary.unlink(missing_ok=True)
        times = np.asarray(all_open_times, dtype=np.int64)
        if times.size:
            quality["duplicate_timestamps"] = int(times.size - np.unique(times).size)
            quality["observed_start_utc"] = pd.to_datetime(int(times.min()), unit="ms", utc=True).isoformat()
            quality["observed_end_utc"] = pd.to_datetime(int(times.max()), unit="ms", utc=True).isoformat()
        expected_times = np.arange(task.expected_start_ms, task.expected_end_ms, ONE_MINUTE_MS, dtype=np.int64)
        in_expected = times[(times >= task.expected_start_ms) & (times < task.expected_end_ms)]
        missing = np.setdiff1d(expected_times, np.unique(in_expected), assume_unique=False)
        groups = _coalesce_missing(missing)
        for group in groups:
            group["start_utc"] = pd.to_datetime(group.pop("start_ms"), unit="ms", utc=True).isoformat()
            group["end_utc"] = pd.to_datetime(group.pop("end_ms"), unit="ms", utc=True).isoformat()
            group["symbol"] = task.symbol
            group["month"] = task.month
        quality["missing_intervals"] = groups
        quality["missing_minutes"] = int(len(missing))
        metadata = {"source_sha256": digest, "format_version": CONVERSION_VERSION, "quality": quality}
        temporary_meta = Path(str(metadata_path) + ".tmp")
        temporary_meta.write_text(json.dumps(metadata, indent=2, default=str))
        os.replace(temporary_meta, metadata_path)
        return output, quality
    except Exception:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        raise


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    if rows:
        pd.DataFrame(rows).to_csv(temporary, index=False)
    else:
        pd.DataFrame(columns=columns or []).to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def missing_file_rows(tasks: list[ArchiveTask]) -> list[dict[str, Any]]:
    rows = []
    for task in tasks:
        if task.available:
            continue
        rows.append({
            "symbol": task.symbol, "month": task.month,
            "expected_start_utc": pd.to_datetime(task.expected_start_ms, unit="ms", utc=True).isoformat(),
            "expected_end_exclusive_utc": pd.to_datetime(task.expected_end_ms, unit="ms", utc=True).isoformat(),
            "expected_rows": task.expected_rows, "archive_url": task.archive_url,
            "status": "unavailable_from_public_archive_index",
            "details": "No matching monthly ZIP key was present in Binance Data Vision listing.",
        })
    return rows


def write_reports(
    root: Path,
    inventory: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    tasks: list[ArchiveTask],
    db: ManifestDB,
    quality_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    preflight: dict[str, Any],
) -> None:
    report_dir = root / "reports/phase1"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(report_dir / "symbol_inventory.csv", inventory)
    write_csv_atomic(report_dir / "unresolved_symbols.csv", unresolved, [
        "symbol", "archive_months", "archive_source", "reason",
    ])
    manifest_rows = db.rows()
    manifest_columns = list(manifest_rows[0]) if manifest_rows else [
        "symbol", "month", "archive_url", "archive_path", "expected_size", "expected_rows",
        "expected_start_ms", "expected_end_ms", "available", "download_status", "checksum_status",
        "zip_status", "conversion_status", "sha256", "actual_size", "total_rows", "parquet_rows",
        "quality_json", "error", "updated_at",
    ]
    write_csv_atomic(report_dir / "download_manifest.csv", manifest_rows, manifest_columns)
    unavailable = missing_file_rows(tasks)
    for row in db.rows():
        if row["download_status"] == "unavailable" and not any(x["symbol"] == row["symbol"] and x["month"] == row["month"] for x in unavailable):
            unavailable.append({
                "symbol": row["symbol"], "month": row["month"], "expected_start_utc": pd.to_datetime(row["expected_start_ms"], unit="ms", utc=True).isoformat(),
                "expected_end_exclusive_utc": pd.to_datetime(row["expected_end_ms"], unit="ms", utc=True).isoformat(),
                "expected_rows": row["expected_rows"], "archive_url": row["archive_url"], "status": "unavailable", "details": row["error"],
            })
    write_csv_atomic(report_dir / "unavailable_archives.csv", unavailable, [
        "symbol", "month", "expected_start_utc", "expected_end_exclusive_utc", "expected_rows",
        "archive_url", "status", "details",
    ])
    db_rows = manifest_rows
    failures = [row for row in db_rows if row["download_status"] == "failed" or row["conversion_status"] == "failed"]
    write_csv_atomic(report_dir / "failed_downloads.csv", failures, manifest_columns)

    summary = {
        "period_start_utc_inclusive": START.isoformat(),
        "period_end_utc_exclusive": END.isoformat(),
        "timeframe": "1m",
        "market": "Binance USDⓈ-M Futures",
        "quote_asset": "USDT",
        "contract_type": "PERPETUAL",
        "symbols_in_inventory": len(inventory),
        "verified_eligible_symbols": sum(bool(row["eligible_for_download"]) for row in inventory),
        "historical_symbols_unresolved": len(unresolved),
        "monthly_archive_tasks": len(tasks),
        "archives_available_in_listing": sum(task.available for task in tasks),
        "archives_unavailable": len(unavailable),
        "archives_downloaded_or_verified": sum(row["zip_status"] == "verified" for row in db_rows),
        "archives_failed": len(failures),
        "parquet_partitions": sum(row["conversion_status"] == "converted" or row["conversion_status"] == "verified_existing" for row in db_rows),
        "total_source_records": sum(int(row.get("source_records") or 0) for row in quality_rows),
        "total_data_rows": sum(int(row.get("total_rows") or 0) for row in quality_rows),
        "total_parquet_rows": sum(int(row.get("parquet_rows") or 0) for row in quality_rows),
        "total_missing_minutes": sum(int(row.get("missing_minutes") or 0) for row in quality_rows),
        "total_duplicate_timestamps": sum(int(row.get("duplicate_timestamps") or 0) for row in quality_rows),
        "total_outside_expected_symbol_range_rows": sum(int(row.get("outside_expected_symbol_range_rows") or 0) for row in quality_rows),
        "partitions_with_outside_expected_symbol_range_rows": sum(
            int(int(row.get("outside_expected_symbol_range_rows") or 0) > 0) for row in quality_rows
        ),
        "total_invalid_ohlc_rows": sum(int(row.get("invalid_ohlc_rows") or 0) for row in quality_rows),
        "total_negative_volume_rows": sum(int(row.get("negative_volume_rows") or 0) for row in quality_rows),
        "total_quarantined_rows": sum(int(row.get("quarantined_rows") or 0) for row in quality_rows),
        "preflight_required_bytes": preflight.get("required_bytes"),
        "preflight_available_bytes": preflight.get("available_bytes"),
        "archive_bytes_on_disk": sum(Path(task.archive_path).stat().st_size for task in tasks if Path(task.archive_path).exists()),
        "parquet_bytes_on_disk": sum(p.stat().st_size for p in (root / "data/raw/binance_usdm/parquet/klines_1m").rglob("*.parquet")) if (root / "data/raw/binance_usdm/parquet/klines_1m").exists() else 0,
        "unresolved_symbols_csv": "unresolved_symbols.csv",
    }
    write_json_atomic(report_dir / "preflight.json", preflight)
    write_json_atomic(report_dir / "summary.json", summary)
    quality_flat = []
    for item in quality_rows:
        flat = {key: value for key, value in item.items() if key != "missing_intervals"}
        flat["missing_interval_groups"] = len(item.get("missing_intervals", []))
        quality_flat.append(flat)
    quality_columns = list(quality_flat[0]) if quality_flat else [
        "symbol", "month", "source_sha256", "expected_rows", "expected_start_utc",
        "expected_end_exclusive_utc", "source_records", "header_rows", "total_rows", "parquet_rows",
        "quarantined_rows",
        "invalid_numeric_values", "invalid_timestamp_rows", "duplicate_timestamps", "missing_minutes",
        "invalid_ohlc_rows", "negative_volume_rows", "out_of_period_rows",
        "outside_expected_symbol_range_rows", "non_finite_numeric_rows", "misaligned_open_times",
        "invalid_close_time_rows", "empty_archive", "observed_start_utc", "observed_end_utc",
        "missing_interval_groups",
    ]
    write_csv_atomic(report_dir / "data_quality.csv", quality_flat, quality_columns)
    write_csv_atomic(report_dir / "missing_intervals.csv", gap_rows, [
        "missing_minutes", "start_utc", "end_utc", "symbol", "month",
    ])

    inventory_df = pd.DataFrame(inventory)
    quality_df = pd.DataFrame(quality_flat)
    manifest_df = pd.DataFrame(db_rows)
    unavailable_df = pd.DataFrame(unavailable, columns=[
        "symbol", "month", "expected_start_utc", "expected_end_exclusive_utc", "expected_rows",
        "archive_url", "status", "details",
    ])
    gap_columns = ["missing_minutes", "start_utc", "end_utc", "symbol", "month"]
    gap_df = pd.DataFrame(gap_rows, columns=gap_columns)
    monthly_rows: list[dict[str, Any]] = []
    for month in MONTHS:
        month_tasks = [task for task in tasks if task.month == month]
        month_manifest = [row for row in db_rows if row["month"] == month]
        month_quality = [row for row in quality_rows if row["month"] == month]
        monthly_rows.append({
            "month": month,
            "expected_symbol_months": len(month_tasks),
            "archives_available": sum(task.available for task in month_tasks),
            "archives_verified": sum(row["zip_status"] == "verified" for row in month_manifest),
            "archives_unavailable": sum(row["download_status"] == "unavailable" for row in month_manifest),
            "archives_failed": sum(row["download_status"] == "failed" or row["conversion_status"] == "failed" for row in month_manifest),
            "rows": sum(int(row.get("total_rows") or 0) for row in month_quality),
            "missing_minutes": sum(int(row.get("missing_minutes") or 0) for row in month_quality),
            "duplicate_timestamps": sum(int(row.get("duplicate_timestamps") or 0) for row in month_quality),
            "archive_bytes": sum(int(row.get("actual_size") or 0) for row in month_manifest),
        })
    monthly_df = pd.DataFrame(monthly_rows)
    overall_df = pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()])
    quality_sheets = {
        "Data quality": quality_df,
        "Missing intervals": gap_df.iloc[:1_000_000],
        "Unavailable files": unavailable_df,
        "Symbol inventory": inventory_df,
    }
    sample_rows: list[pd.DataFrame] = []
    parquet_root = root / "data/raw/binance_usdm/parquet/klines_1m"
    for partition in sorted(parquet_root.rglob("*.parquet"))[:30] if parquet_root.exists() else []:
        try:
            frame = pd.read_parquet(partition).head(10)
            frame.insert(0, "sample_source", str(partition.relative_to(root)))
            sample_rows.append(frame)
        except Exception:
            continue
    sample_df = pd.concat(sample_rows, ignore_index=True) if sample_rows else pd.DataFrame(columns=["sample_source", *RAW_COLUMNS])
    for column in sample_df.columns:
        if isinstance(sample_df[column].dtype, pd.DatetimeTZDtype):
            sample_df[column] = sample_df[column].astype(str)
    summary_path = report_dir / "download_summary.xlsx"
    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        overall_df.to_excel(writer, sheet_name="Overall summary", index=False)
        inventory_df.to_excel(writer, sheet_name="Symbol inventory", index=False)
        monthly_df.to_excel(writer, sheet_name="Monthly statistics", index=False)
        quality_df.to_excel(writer, sheet_name="Data quality checks", index=False)
        gap_df.iloc[:1_000_000].to_excel(writer, sheet_name="Missing intervals", index=False)
        unavailable_df.to_excel(writer, sheet_name="Unavailable files", index=False)
        sample_df.to_excel(writer, sheet_name="Sample candles", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    with pd.ExcelWriter(report_dir / "data_quality_summary.xlsx", engine="openpyxl") as writer:
        for name, frame in quality_sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions


def preflight(root: Path, tasks: list[ArchiveTask]) -> dict[str, Any]:
    present = [task for task in tasks if task.available]
    download_bytes = sum(int(task.expected_size or 0) + int(task.expected_checksum_size or 0) for task in present)
    existing_valid_bytes = sum(Path(task.archive_path).stat().st_size for task in tasks if Path(task.archive_path).exists())
    new_archive_bytes = max(0, download_bytes - existing_valid_bytes)
    # Reserve 2.2x archive bytes for the Parquet copy plus a 25% work-space margin.
    parquet_reserve = int(download_bytes * 2.2)
    required_bytes = int((new_archive_bytes + parquet_reserve) * 1.25 + 512 * 1024 * 1024)
    available_bytes = shutil.disk_usage(root).free
    return {
        "estimated_task_count": len(tasks),
        "estimated_downloadable_archive_count": len(present),
        "estimated_unavailable_archive_count": len(tasks) - len(present),
        "estimated_archive_and_checksum_bytes": download_bytes,
        "estimated_new_archive_bytes": new_archive_bytes,
        "reserved_parquet_bytes": parquet_reserve,
        "required_bytes": required_bytes,
        "available_bytes": available_bytes,
        "sufficient_disk_space": available_bytes >= required_bytes,
        "estimate_method": "Exact Content-Length values from Binance public S3 listing for listed ZIP/CHECKSUM objects; 2.2x archive size reserved for Parquet and 25% work-space margin plus 512 MiB.",
        "calculated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _convert_archive_worker(task_tuple: tuple[ArchiveTask, str, str, str]) -> tuple[str, str, bool, str, dict[str, Any] | None, str]:
    task, archive_path_str, root_str, digest = task_tuple
    archive_path = Path(archive_path_str)
    root = Path(root_str)
    try:
        actual_digest = digest or sha256_file(archive_path)
        parquet_path, quality = convert_archive(task, archive_path, root, actual_digest)
        return (task.symbol, task.month, True, str(parquet_path), quality, "")
    except Exception as exc:
        return (task.symbol, task.month, False, "", None, f"conversion {type(exc).__name__}: {exc}")


def acquire(root: Path, concurrency: int = 4, smoke_only: bool = False, convert_workers: int = 1) -> int:
    report_dir = root / "reports/phase1"
    report_dir.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(0.15)
    print("Loading pinned Binance USD-M symbol metadata and June-November archive index...", flush=True)
    info = load_exchange_info_snapshot(root / EXCHANGE_INFO_SNAPSHOT)
    index_cache = root / "data/raw/binance_usdm/archive_index_2026-06_2026-11.json"
    objects = load_archive_index(root / ARCHIVE_INDEX_SNAPSHOT)
    write_json_atomic(index_cache, list(objects.values()))
    print(
        f"Using bundled archive index ({len(objects):,} ZIP/CHECKSUM objects); "
        "no exchange API or archive listing request is needed.",
        flush=True,
    )
    inventory, unresolved = build_inventory(info, objects)
    tasks = build_tasks(root, info, objects)
    if smoke_only:
        tasks = [task for task in tasks if task.symbol == "BTCUSDT" and task.month == "2026-06"]
        if not tasks:
            print("No BTCUSDT June 2026 task in exchange metadata or archive index", file=sys.stderr)
            return 2
    plan = preflight(root, tasks)
    write_csv_atomic(report_dir / "symbol_inventory.csv", inventory)
    write_csv_atomic(report_dir / "unresolved_symbols.csv", unresolved)
    write_json_atomic(report_dir / "preflight.json", plan)
    print(
        f"Preflight: {plan['estimated_task_count']} expected symbol-month archives; "
        f"{plan['estimated_downloadable_archive_count']} listed, "
        f"{plan['estimated_unavailable_archive_count']} unavailable; "
        f"listed ZIP/checksum bytes about {plan['estimated_archive_and_checksum_bytes']:,}; "
        f"free {plan['available_bytes']:,}; reserve {plan['required_bytes']:,}.", flush=True,
    )
    if not plan["sufficient_disk_space"]:
        print("Insufficient disk space. No bulk downloads started.", file=sys.stderr)
        return 3
    db = ManifestDB(report_dir / "progress.sqlite")
    for task in tasks:
        db.upsert_task(task)
    outcomes: list[dict[str, Any]] = []
    work = [task for task in tasks if task.available]
    for task in tasks:
        if not task.available:
            db.update(task.symbol, task.month, download_status="unavailable", checksum_status="unavailable", zip_status="unavailable", error="ZIP object absent from Binance public archive index")
    print(f"Downloading and verifying {len(work)} available archives with concurrency={concurrency}...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {pool.submit(download_one, task, db, limiter, root): task for task in work}
        for index, future in enumerate(concurrent.futures.as_completed(future_map), start=1):
            outcome = future.result()
            outcomes.append(outcome)
            print(f"[{index}/{len(work)}] {outcome['symbol']} {outcome['month']}: {outcome['status']}", flush=True)

    quality_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    statuses = {(row["symbol"], row["month"]): row for row in db.rows()}
    convert_jobs: list[tuple[ArchiveTask, str, str, str]] = []
    for task in tasks:
        archive_path = Path(task.archive_path)
        row_status = statuses.get((task.symbol, task.month))
        if not row_status or row_status["zip_status"] != "verified" or not archive_path.exists():
            continue
        convert_jobs.append((task, str(archive_path), str(root), row_status["sha256"] or ""))

    if int(convert_workers) > 1 and len(convert_jobs) > 1:
        import multiprocessing

        max_cw = min(int(convert_workers), len(convert_jobs))
        print(f"Converting {len(convert_jobs)} verified archives to Parquet with {max_cw} CPU workers...", flush=True)
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_cw, mp_context=ctx) as pool:
            for symbol, month, ok, pq_str, quality, err in pool.map(_convert_archive_worker, convert_jobs):
                if ok and quality is not None:
                    db.update(symbol, month, conversion_status="converted", total_rows=quality["total_rows"], parquet_rows=quality["parquet_rows"], quality_json=json.dumps(quality), error="")
                    quality_rows.append(quality)
                    gap_rows.extend(quality["missing_intervals"])
                    print(f"Converted {symbol} {month} ({quality['parquet_rows']:,} rows) to {Path(pq_str).relative_to(root)}", flush=True)
                else:
                    db.update(symbol, month, conversion_status="failed", error=err)
                    print(f"Conversion failed for {symbol} {month}: {err}", file=sys.stderr, flush=True)
    else:
        for task, archive_path_str, _root_str, digest in convert_jobs:
            archive_path = Path(archive_path_str)
            try:
                actual_digest = digest or sha256_file(archive_path)
                parquet_path, quality = convert_archive(task, archive_path, root, actual_digest)
                db.update(task.symbol, task.month, conversion_status="converted", total_rows=quality["total_rows"], parquet_rows=quality["parquet_rows"], quality_json=json.dumps(quality), error="")
                quality_rows.append(quality)
                gap_rows.extend(quality["missing_intervals"])
                print(f"Converted {task.symbol} {task.month} ({quality['parquet_rows']:,} rows) to {parquet_path.relative_to(root)}", flush=True)
            except Exception as exc:
                db.update(task.symbol, task.month, conversion_status="failed", error=f"conversion {type(exc).__name__}: {exc}")
                print(f"Conversion failed for {task.symbol} {task.month}: {exc}", file=sys.stderr, flush=True)
    quality_by_pair = {(row["symbol"], row["month"]): row for row in quality_rows}
    for row in db.rows():
        if row["conversion_status"] in ("converted", "verified_existing") and (row["symbol"], row["month"]) not in quality_by_pair and row["quality_json"]:
            try:
                quality = json.loads(row["quality_json"])
                quality_rows.append(quality)
                gap_rows.extend(quality.get("missing_intervals", []))
            except ValueError:
                pass
    write_reports(root, inventory, unresolved, tasks, db, quality_rows, gap_rows, plan)
    failed = sum(item["status"] == "failed" for item in outcomes)
    conversion_failed = sum(row["conversion_status"] == "failed" for row in db.rows())
    db.close()
    print(f"Reports written under {report_dir}", flush=True)
    return 1 if failed or conversion_failed else 0


def write_manual_instructions(root: Path) -> None:
    report_dir = root / "reports/phase1"
    report_dir.mkdir(parents=True, exist_ok=True)
    text = """# Phase 1 manual verification

## Files and folders

- Original verified Binance ZIP archives: `data/raw/binance_usdm/archives/<SYMBOL>/1m/`.
- Partitioned Parquet data: `data/raw/binance_usdm/parquet/klines_1m/symbol=<SYMBOL>/year=2026/month=<MM>/`.
- Excel summary and sample workbook: `reports/phase1/download_summary.xlsx`.
- Focused data-quality workbook: `reports/phase1/data_quality_summary.xlsx`.
- Symbol source/classification inventory: `reports/phase1/symbol_inventory.csv`.
- Download/checksum/conversion manifest: `reports/phase1/download_manifest.csv`.
- Unverified historical symbols: `reports/phase1/unresolved_symbols.csv`.
- Unavailable archives: `reports/phase1/unavailable_archives.csv`.
- Genuine download or conversion failures: `reports/phase1/failed_downloads.csv`.
- Detailed data-quality and missing-interval CSVs: `reports/phase1/data_quality.csv` and `reports/phase1/missing_intervals.csv`.

## Inspect a Parquet partition

Set up dependencies once from the project directory:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

Then inspect a partition:

```bash
.venv/bin/python - <<'PY'
import pandas as pd
path = 'data/raw/binance_usdm/parquet/klines_1m/symbol=BTCUSDT/year=2026/month=06/BTCUSDT-1m-2026-06.parquet'
df = pd.read_parquet(path)
print(df.dtypes)
print(df.head(20).to_string(index=False))
PY
```

Use the exact filename shown in the partition directory if it differs. Alternatively, list files first:

```bash
find data/raw/binance_usdm/parquet/klines_1m -name '*.parquet' | sort | head
```

To inspect another symbol/month, replace the `symbol=...` and `month=...` partition directories and filename. Timestamps are stored as UTC timestamps (`open_time_utc`, `close_time_utc`) alongside their original millisecond fields.

## Open reports and check counts

Open `reports/phase1/download_summary.xlsx` in LibreOffice Calc or Excel. Its sheets show overall totals, symbol classifications, monthly archive totals, quality checks, missing intervals, unavailable files, and sample candles. `data_quality_summary.xlsx` contains the quality-focused sheets. To count verified eligible symbols from the CSV:

```bash
.venv/bin/python - <<'PY'
import pandas as pd
df = pd.read_csv('reports/phase1/symbol_inventory.csv')
print('Inventory symbols:', df['symbol'].nunique())
print('Verified eligible:', df['eligible_for_download'].astype(str).str.lower().eq('true').sum())
print('Unresolved historical symbols:', len(pd.read_csv('reports/phase1/unresolved_symbols.csv')))
PY
```

Rows in `download_manifest.csv` with `zip_status=verified` passed both the archive SHA-256 check and ZIP CRC test. Look for `download_status=unavailable` in `unavailable_archives.csv`, and for `download_status=failed` or `conversion_status=failed` in `failed_downloads.csv`. The `classification` and `verification_notes` columns explain which symbols were included, excluded, or left unresolved. Unresolved symbols are not mixed into the verified perpetual Parquet dataset.

The `outside_expected_symbol_range_rows` column in `data_quality.csv` flags archived candles that fall before the pinned exchange metadata snapshot's `onboardDate` or at/after its `deliveryDate`. These records remain in Parquet and are not silently dropped. Review the affected symbol-months against the archive and historical contract notices before using those rows; metadata captured on 2026-12-17 can differ from later exchange updates.

## Independently verify a ZIP checksum

Each `.zip` has a sibling `.zip.CHECKSUM` file. For example:

```bash
cd data/raw/binance_usdm/archives/BTCUSDT/1m
sha256sum -c BTCUSDT-1m-2026-06.zip.CHECKSUM
unzip -t BTCUSDT-1m-2026-06.zip
```

The checksum file is the official Binance SHA-256 value and names the corresponding ZIP.

## Rerun or resume

From the project directory:

```bash
.venv/bin/python phase1_binance.py acquire
.venv/bin/python phase1_binance.py resume
.venv/bin/python -m pytest -q
```

Both commands use the bundled, validated metadata for the fixed June-November 2026 study, verify existing files before reuse, skip already verified ZIPs and Parquet partitions, and resume interrupted `.part` downloads with HTTP Range requests when supported. `acquire` is the standard initial run; `resume` is the same restartable process for an interrupted run. You can adjust conservative download concurrency with `--concurrency 2` (default 4; maximum 16). Internet access is only needed to download the actual ZIP and checksum files from Binance Data Vision.
"""
    (report_dir / "manual_verification.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Binance USDⓈ-M historical 1m kline Phase 1 acquisition")
    parser.add_argument("command", choices=("acquire", "resume", "smoke-test"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--convert-workers", type=int, default=1, help="Parallel ZIP-to-Parquet CPU workers (default: 1)")
    args = parser.parse_args(argv)
    if not 1 <= args.concurrency <= 16:
        parser.error("--concurrency must be between 1 and 16")
    if args.convert_workers < 1:
        parser.error("--convert-workers must be >= 1")
    root = args.root.resolve()
    (root / "reports/phase1").mkdir(parents=True, exist_ok=True)
    write_manual_instructions(root)
    return acquire(root, concurrency=args.concurrency, smoke_only=args.command == "smoke-test", convert_workers=args.convert_workers)


if __name__ == "__main__":
    raise SystemExit(main())
