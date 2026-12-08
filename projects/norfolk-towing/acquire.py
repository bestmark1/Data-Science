"""Сбор данных двадцать первого кейса: эвакуация и штрафстоянки Норфолка.

Полнота сверяется счётом строк, объявленным до опечатывания: 13 573.

ПЕРСОНАЛЬНЫЕ СВЕДЕНИЯ НЕ ЗАПРАШИВАЮТСЯ. `vin_number` и `license_plate`
прямо идентифицируют автомобиль и владельца; `towed_from` содержит уличные и
частные адреса эвакуации (7 654 уникальных строк на 13 207 непустых). Все три
колонки исключены на уровне запроса SoQL.

Страницы упорядочены по внутреннему ключу `:id`.
"""

from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dsx.io.manifest import build_manifest, write_manifest

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw"
MANIFEST = PROJECT / "manifest.yaml"
TARGET = RAW / "norfolk_towing_2021_2025.csv"

HOST = "data.norfolk.gov"
DATASET = "4dwc-v3t8"
LICENSE = "открытые данные города Норфолк, Вирджиния (объявлено источником)"

WHERE = (
    "gate_arrived_date >= '2021-07-01T00:00:00' "
    "AND gate_arrived_date < '2025-07-01T00:00:00'"
)
EXPECTED = 13_573
"""Число строк, прочитанное ДО опечатывания. Расхождение означает, что
популяция изменилась под руками, и сбор останавливается."""

# 39 из 42 колонок источника: `vin_number`, `license_plate`, `towed_from`
# исключены как PII и частные адреса.
FIELDS = (
    "trip_ticket_number",
    "gate_arrived_date",
    "vehicle_type",
    "vehicle_make",
    "vehicle_model",
    "vehicle_year",
    "vehicle_color",
    "storage_lot",
    "tow_type",
    "extended_hold",
    "auction_date",
    "towing_fee",
    "towed_miles_fee",
    "winch_fee",
    "storage_fee",
    "admin_fee",
    "adjust_fee",
    "key_fee",
    "dealer_key_fee",
    "delinquent_owed",
    "delinquent_paid",
    "parking_tickets_owed",
    "parking_tickets_paid",
    "amount_paid1",
    "amount_paid2",
    "amount_paid3",
    "additional_storage_owed",
    "additional_storage_paid",
    "sold_for",
    "auction_cash_amount",
    "auction_visa_amount",
    "auction_master_card_amount",
    "auction_amer_expr_amount",
    "auction_check_amount",
    "auction_mo_amount",
    "auction_tele_check_amount",
    "crusher_pay_amount",
    "released_date",
    "release_status",
)

PAGE_SIZE = 25_000


def _fetch(offset: int, attempts: int = 4) -> str:
    query = (
        f"SELECT {', '.join(FIELDS)} WHERE {WHERE} ORDER BY :id LIMIT {PAGE_SIZE} OFFSET {offset}"
    )
    url = f"https://{HOST}/resource/{DATASET}.csv?$query=" + urllib.parse.quote(query)
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dsx-case21/1.0"})
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.read().decode("utf-8")
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            http.client.IncompleteRead,
            ConnectionError,
        ):
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2**attempt)
    raise RuntimeError("недостижимо")


def main() -> int:
    if MANIFEST.is_file():
        print(f"Манифест уже зафиксирован: {MANIFEST}. Замена данных требует поправки.")
        return 0
    RAW.mkdir(parents=True, exist_ok=True)

    if TARGET.is_file():
        print(f"Файл уже получен: {TARGET.name}")
    else:
        partial = TARGET.with_suffix(".csv.part")
        rows = 0
        with partial.open("w", encoding="utf-8") as out:
            offset = 0
            while True:
                page = _fetch(offset)
                lines = page.splitlines()
                if offset == 0:
                    out.write(lines[0] + "\n")
                body = lines[1:]
                if not body:
                    break
                out.write("\n".join(body) + "\n")
                rows += len(body)
                offset += PAGE_SIZE
                print(f"  получено {rows:,}")
        if rows != EXPECTED:
            partial.unlink()
            print(
                f"Строк получено {rows:,}, а объявлено до опечатывания {EXPECTED:,}: "
                "популяция изменилась, сбор остановлен",
                file=sys.stderr,
            )
            return 1
        partial.rename(TARGET)

    print(f"  {TARGET.name}: {TARGET.stat().st_size / 1048576:.1f} МБ")
    manifest = build_manifest(
        RAW,
        source="Норфолк (Вирджиния): эвакуация и штрафстоянки (Office of Towing & Recovery)",
        license=LICENSE,
        url=f"https://{HOST}/d/{DATASET}",
    )
    write_manifest(manifest, MANIFEST)
    print(f"Манифест зафиксирован: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
