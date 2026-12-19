import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from phase1_binance import (
    ARCHIVE_INDEX_SNAPSHOT,
    EXCHANGE_INFO_SNAPSHOT,
    ArchiveTask,
    DownloadError,
    ManifestDB,
    RateLimiter,
    UnavailableArchive,
    build_inventory,
    build_tasks,
    convert_archive,
    download_file,
    download_one,
    load_archive_index,
    load_exchange_info_snapshot,
    parse_checksum,
    validate_zip,
    verify_local_archive,
    write_reports,
)


def make_zip(rows: list[list[str]]) -> bytes:
    raw = "".join(",".join(row) + "\n" for row in rows).encode()
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("TESTUSDT-1m-2026-06.csv", raw)
    return result.getvalue()


def row(open_ms: int, close_ms: int | None = None, open_price: str = "10") -> list[str]:
    return [
        str(open_ms), open_price, "12", "9", "11", "5",
        str(close_ms if close_ms is not None else open_ms + 59_999),
        "55", "2", "3", "33", "0",
    ]


def test_bundled_phase1_metadata_reproduces_the_fixed_archive_plan():
    root = Path(__file__).resolve().parents[1]
    info = load_exchange_info_snapshot(root / EXCHANGE_INFO_SNAPSHOT)
    objects = load_archive_index(root / ARCHIVE_INDEX_SNAPSHOT)
    tasks = build_tasks(root, info, objects)

    assert len(info) >= 900
    assert len(objects) == 10_722
    assert len(tasks) == 3_184
    assert sum(task.available for task in tasks) == 3_177
    assert {task.month for task in tasks} == {f"2026-{month:02d}" for month in range(6, 12)}
    assert any(task.symbol == "BTCUSDT" and task.month == "2026-06" and task.available for task in tasks)


def test_archive_index_rejects_a_malformed_key(tmp_path):
    path = tmp_path / "archive-index.json"
    path.write_text(json.dumps([{
        "key": "data/futures/um/monthly/klines/BTCUSDT/1m/not-a-binance-key.zip",
        "symbol": "BTCUSDT", "month": "2026-06", "kind": "archive", "size": 100,
    }]))
    with pytest.raises(DownloadError, match="Invalid 2026 USD-M archive key"):
        load_archive_index(path)


class FakeResponse:
    def __init__(self, body: bytes = b"", status: int = 200, headers: dict | None = None, fail_after: int | None = None):
        self.body = body
        self.status_code = status
        self.headers = headers or {}
        self.fail_after = fail_after
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise __import__("requests").HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        emitted = 0
        for start in range(0, len(self.body), chunk_size):
            chunk = self.body[start:start + chunk_size]
            yield chunk
            emitted += len(chunk)
            if self.fail_after is not None and emitted >= self.fail_after:
                raise __import__("requests").ConnectionError("simulated interruption")

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, routes: dict[str, bytes], interrupt_once: bool = False, retry_once: bool = False):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []
        self.interrupt_once = interrupt_once
        self.retry_once = retry_once

    def get(self, url, headers=None, stream=True, timeout=None, **kwargs):
        headers = headers or {}
        self.calls.append((url, headers))
        if self.retry_once:
            self.retry_once = False
            return FakeResponse(status=503)
        if url not in self.routes:
            return FakeResponse(status=404)
        body = self.routes[url]
        range_header = headers.get("Range")
        if range_header:
            offset = int(range_header.removeprefix("bytes=").removesuffix("-"))
            return FakeResponse(body[offset:], status=206, headers={"Content-Range": f"bytes {offset}-{len(body)-1}/{len(body)}"})
        if self.interrupt_once:
            self.interrupt_once = False
            return FakeResponse(body, status=200, fail_after=max(1, len(body) // 2))
        return FakeResponse(body)


def make_task(tmp_path: Path, archive_data: bytes, available: bool = True, archive_size: int | None = None) -> ArchiveTask:
    archive = tmp_path / "archives/TESTUSDT/1m/TESTUSDT-1m-2026-06.zip"
    checksum = Path(str(archive) + ".CHECKSUM")
    return ArchiveTask(
        symbol="TESTUSDT", month="2026-06", archive_url="https://example.test/archive.zip",
        checksum_url="https://example.test/archive.zip.CHECKSUM", archive_path=str(archive),
        checksum_path=str(checksum), expected_size=archive_size if archive_size is not None else len(archive_data),
        expected_checksum_size=None, expected_start_ms=1_780_272_000_000,
        expected_end_ms=1_780_272_180_000, expected_rows=3, available=available,
    )


def test_download_file_and_checksum_success(tmp_path):
    payload = b"small archive payload"
    path = tmp_path / "payload.zip"
    session = FakeSession({"https://example.test/file": payload})
    result = download_file("https://example.test/file", path, len(payload), session, RateLimiter(0), backoff=0)
    assert result.read_bytes() == payload
    checksum_path = tmp_path / "payload.zip.CHECKSUM"
    checksum_path.write_text(f"{hashlib.sha256(payload).hexdigest()}  payload.zip\n")
    assert parse_checksum(checksum_path, "payload.zip") == hashlib.sha256(payload).hexdigest()
    assert len(session.calls) == 1


def test_checksum_filename_supports_unicode_symbol_names(tmp_path):
    path = tmp_path / "币安人生USDT-1m-2026-06.zip.CHECKSUM"
    digest = hashlib.sha256(b"archive").hexdigest()
    path.write_text(f"{digest}  币安人生USDT-1m-2026-06.zip\n", encoding="utf-8")
    assert parse_checksum(path, "币安人生USDT-1m-2026-06.zip") == digest


def test_checksum_failure_is_detected(tmp_path):
    checksum_path = tmp_path / "payload.zip.CHECKSUM"
    checksum_path.write_text(f"{'0' * 64}  payload.zip\n")
    assert parse_checksum(checksum_path, "payload.zip") == "0" * 64
    assert hashlib.sha256(b"different file").hexdigest() != parse_checksum(checksum_path, "payload.zip")
    with pytest.raises(DownloadError, match="refers to"):
        parse_checksum(checksum_path, "another.zip")


def test_checksum_verification_rejects_corrupted_archive(tmp_path):
    payload = make_zip([row(1_780_272_000_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    checksum_path = Path(task.checksum_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload + b"corruption")
    checksum_path.write_text(f"{hashlib.sha256(payload).hexdigest()}  {archive_path.name}\n")
    verified, digest, reason = verify_local_archive(task, archive_path, checksum_path)
    assert not verified
    assert digest != hashlib.sha256(payload).hexdigest()
    assert "SHA-256 mismatch" in reason


def test_invalid_zip_is_rejected():
    valid, reason = validate_zip(Path(__file__))
    assert not valid
    assert "invalid ZIP" in reason or "expected one CSV" in reason


def test_interrupted_download_resumes_with_range(tmp_path):
    payload = b"0123456789abcdef" * 10
    session = FakeSession({"https://example.test/resume": payload}, interrupt_once=True)
    result = download_file("https://example.test/resume", tmp_path / "resume.bin", len(payload), session, RateLimiter(0), max_attempts=3, chunk_size=10, backoff=0)
    assert result.read_bytes() == payload
    assert session.calls[0][1] == {}
    assert session.calls[1][1]["Range"].startswith("bytes=")


def test_temporary_http_failure_retries(tmp_path):
    payload = b"retry me"
    session = FakeSession({"https://example.test/retry": payload}, retry_once=True)
    result = download_file("https://example.test/retry", tmp_path / "retry.bin", len(payload), session, RateLimiter(0), max_attempts=3, backoff=0)
    assert result.read_bytes() == payload
    assert len(session.calls) == 2


def test_missing_archive_is_classified_separately(tmp_path):
    task = make_task(tmp_path, b"", available=False)
    db = ManifestDB(tmp_path / "progress.sqlite")
    db.upsert_task(task)
    result = download_one(task, db, RateLimiter(0), tmp_path)
    assert result["status"] == "unavailable"
    assert db.rows()[0]["download_status"] == "unavailable"
    db.close()


def test_csv_to_parquet_timestamp_and_numeric_parsing(tmp_path):
    base = 1_780_272_000_000
    payload = make_zip([row(base), row(base + 60_000), row(base + 120_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    parquet_path, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    data = pd.read_parquet(parquet_path)
    assert len(data) == 3
    assert data["open_time_ms"].dtype == "int64"
    assert str(data["open_time_utc"].dtype) == "datetime64[ms, UTC]"
    assert data["open"].dtype == "float64"
    assert data["number_of_trades"].dtype == "int64"
    assert data["open"].tolist() == [10.0, 10.0, 10.0]
    assert quality["missing_minutes"] == 0
    assert quality["invalid_numeric_values"] == 0


def test_optional_binance_csv_header_is_not_quarantined(tmp_path):
    base = 1_780_272_000_000
    header = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    payload = make_zip([header, row(base), row(base + 60_000), row(base + 120_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    parquet_path, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    assert len(pd.read_parquet(parquet_path)) == 3
    assert quality["source_records"] == 4
    assert quality["header_rows"] == 1
    assert quality["total_rows"] == 3
    assert quality["quarantined_rows"] == 0


def test_duplicate_and_missing_interval_detection(tmp_path):
    base = 1_780_272_000_000
    payload = make_zip([row(base), row(base), row(base + 120_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    _, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    assert quality["duplicate_timestamps"] == 1
    assert quality["missing_minutes"] == 1
    assert quality["missing_intervals"][0]["missing_minutes"] == 1


def test_invalid_ohlc_and_negative_volume_are_reported(tmp_path):
    base = 1_780_272_000_000
    invalid = row(base)
    invalid[2] = "8"  # high is below open and close
    invalid[5] = "-1"
    payload = make_zip([invalid])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    _, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    assert quality["invalid_ohlc_rows"] == 1
    assert quality["negative_volume_rows"] == 1


def test_empty_archive_is_reported(tmp_path):
    header = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    payload = make_zip([header])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    _, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    assert quality["header_rows"] == 1
    assert quality["total_rows"] == 0
    assert quality["empty_archive"] is True


def test_invalid_numeric_rows_are_preserved_in_quarantine(tmp_path):
    base = 1_780_272_000_000
    bad = row(base + 60_000)
    bad[1] = "not-a-price"
    payload = make_zip([row(base), bad, row(base + 120_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    _, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    quarantine = tmp_path / "data/raw/binance_usdm/quarantine/parse_issues/TESTUSDT-1m-2026-06.csv"
    assert quality["total_rows"] == 3
    assert quality["parquet_rows"] == 2
    assert quality["quarantined_rows"] == 1
    assert "not-a-price" in quarantine.read_text()


def test_download_one_skips_redownloading_verified_archive(tmp_path):
    payload = make_zip([row(1_780_272_000_000), row(1_780_272_060_000), row(1_780_272_120_000)])
    checksum = f"{hashlib.sha256(payload).hexdigest()}  TESTUSDT-1m-2026-06.zip\n".encode()
    task = make_task(tmp_path, payload)
    session = FakeSession({task.checksum_url: checksum, task.archive_url: payload})
    db = ManifestDB(tmp_path / "progress.sqlite")
    db.upsert_task(task)
    first = download_one(task, db, RateLimiter(0), tmp_path, session=session)
    calls_after_first = len(session.calls)
    second = download_one(task, db, RateLimiter(0), tmp_path, session=session)
    assert first["status"] == "downloaded_verified"
    assert second["status"] == "verified_existing"
    assert len(session.calls) == calls_after_first
    db.close()


def test_excel_reports_include_required_sheets_and_utc_sample(tmp_path):
    base = 1_780_272_000_000
    payload = make_zip([row(base), row(base + 60_000), row(base + 120_000)])
    task = make_task(tmp_path, payload)
    archive_path = Path(task.archive_path)
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)
    parquet_path, quality = convert_archive(task, archive_path, tmp_path, hashlib.sha256(payload).hexdigest())
    quality["outside_expected_symbol_range_rows"] = 4
    db = ManifestDB(tmp_path / "reports/phase1/progress.sqlite")
    db.upsert_task(task)
    db.update(
        task.symbol, task.month, download_status="downloaded_verified", checksum_status="verified",
        zip_status="verified", conversion_status="converted", sha256=hashlib.sha256(payload).hexdigest(),
        actual_size=len(payload), total_rows=3, parquet_rows=3, quality_json=json.dumps(quality),
    )
    inventory = [{
        "symbol": task.symbol, "source": "test", "classification": "verified",
        "eligible_for_download": True, "quote_asset": "USDT", "contract_type": "PERPETUAL",
        "exchange_status": "TRADING", "onboard_time_utc": "", "delivery_time_utc": "",
        "archive_months_found": task.month, "verification_notes": "test",
    }]
    write_reports(tmp_path, inventory, [], [task], db, [quality], [], {"required_bytes": 0, "available_bytes": 1})
    db.close()
    from openpyxl import load_workbook
    workbook = load_workbook(tmp_path / "reports/phase1/download_summary.xlsx", read_only=True)
    assert workbook.sheetnames == [
        "Overall summary", "Symbol inventory", "Monthly statistics", "Data quality checks",
        "Missing intervals", "Unavailable files", "Sample candles",
    ]
    assert "open_time_utc" in [cell.value for cell in next(workbook["Sample candles"].iter_rows())]
    workbook.close()
    summary = json.loads((tmp_path / "reports/phase1/summary.json").read_text())
    assert summary["total_outside_expected_symbol_range_rows"] == 4
    assert summary["partitions_with_outside_expected_symbol_range_rows"] == 1


def test_official_historical_perpetual_metadata_is_included(tmp_path):
    objects = {
        ("AERGOUSDT", "2026-06", "archive"): {
            "key": "data/futures/um/monthly/klines/AERGOUSDT/1m/AERGOUSDT-1m-2026-06.zip",
            "size": 100,
        },
    }
    inventory, unresolved = build_inventory({}, objects)
    aergo = next(item for item in inventory if item["symbol"] == "AERGOUSDT")
    assert aergo["eligible_for_download"] is True
    assert aergo["classification"] == "verified_usdt_perpetual_historical_official_notices"
    assert not any(item["symbol"] == "AERGOUSDT" for item in unresolved)
    tasks = build_tasks(tmp_path, {}, objects)
    assert [task.month for task in tasks] == ["2026-06", "2026-07"]
    assert [task.available for task in tasks] == [True, False]


def test_settled_archive_alias_remains_unresolved(tmp_path):
    symbol = "AERGOUSDTSETTLEDSETTLED"
    objects = {
        (symbol, "2026-07", "archive"): {
            "key": f"data/futures/um/monthly/klines/{symbol}/1m/{symbol}-1m-2026-07.zip",
            "size": 100,
        },
    }
    inventory, unresolved = build_inventory({}, objects)
    row = next(item for item in inventory if item["symbol"] == symbol)
    assert row["classification"] == "unresolved_historical_settled_archive_alias"
    assert symbol in row["verification_notes"]
    assert any(item["symbol"] == symbol for item in unresolved)
