# Bundled Phase 1 metadata

These small public metadata snapshots make the fixed June-November 2026 Phase 1
run reproducible without querying Binance's live USD-M Futures API or listing
the public object store at startup.

- `binance_usdm_exchange_info_inventory_2026-12-17.csv` contains symbol,
  contract, status, and listing/delivery metadata captured from Binance
  USD-M `exchangeInfo` on 2026-12-17. The study uses this pinned snapshot to
  decide which historical instruments qualify; it does not claim to represent
  later exchange changes.
- `binance_usdm_archive_index_2026-06_2026-11.json` contains the public Binance
  Data Vision object keys and sizes for the six selected months, including ZIP
  and SHA-256 checksum objects. It contains no candle data.

Phase 1 still downloads and verifies the actual archives from
`https://data.binance.vision`. The snapshots only remove live API and object
listing calls from startup. Keep them together with the runner when copying the
project to Kaggle.
