"""Сборка единицы решения двадцать первого кейса: эвакуированный автомобиль.

Единица решения — строка выгрузки (`trip_ticket_number`, уникален в окне).

Построитель НЕ удаляет строки с `released_date < gate_arrived_date` (1 023
строки, 7.54% популяции): это дефект источника, который ядро обязано найти
само проверкой A13 (`event_before_decision`).

В контрольном прогоне (`CLEAN_SENTINELS = False`) построитель НЕ вычищает
заглушки в строковых признаках (`vehicle_color`, `vehicle_make`,
`vehicle_model`) для положительного контроля К-1 §5 (`sentinel_as_value`);
в чистом прогоне (`CLEAN_SENTINELS = True`) заглушки переводятся в `None`.

Срок `deadline_at = gate_arrived_date + 40 дней` опирается на регламент
City of Norfolk Towing & Recovery (`norfolk.gov`): через 40 дней
невостребованные автомобили передаются на аукцион или в утилизацию.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "data" / "raw" / "norfolk_towing_2021_2025.csv"

FORMAT = "%Y-%m-%dT%H:%M:%S%.f"
MOMENTS = ("gate_arrived_date", "released_date", "auction_date")

NUMBERS = (
    "vehicle_year",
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
)

HORIZON_DAYS = 40
CLEAN_SENTINELS = True


def build() -> pl.DataFrame:
    """Собрать таблицу эвакуированных автомобилей Норфолка."""
    frame = pl.read_csv(SOURCE, infer_schema_length=0).with_columns(
        [pl.col(name).str.to_datetime(FORMAT, strict=False) for name in MOMENTS]
        + [
            pl.col("towing_fee")
            .str.replace_all(r"[^0-9.\-]", "")
            .cast(pl.Float64, strict=False)
            .alias("towing_fee")
        ]
        + [pl.col(name).cast(pl.Float64, strict=False) for name in NUMBERS]
    )
    read = frame.height

    kept = frame.filter(
        pl.col("trip_ticket_number").is_not_null() & pl.col("gate_arrived_date").is_not_null()
    ).with_columns(
        (pl.col("gate_arrived_date") + pl.duration(days=HORIZON_DAYS)).alias("deadline_at")
    )
    lost = read - kept.height

    # Отсутствие, записанное значением: флаг CLEAN_SENTINELS=False в контрольном
    # прогоне оставляет заглушки для К-1; True в чистом прогоне переводит их в None.
    if CLEAN_SENTINELS:
        sentinels = {"vehicle_make": "UNKNOWN", "vehicle_model": "N/A", "vehicle_color": "UNKNOWN"}
        cleaned = {
            name: kept.filter(pl.col(name) == value).height for name, value in sentinels.items()
        }
        kept = kept.with_columns(
            [
                pl.when(pl.col(name) == value).then(None).otherwise(pl.col(name)).alias(name)
                for name, value in sentinels.items()
            ]
        )
        print(f"  заглушек вычищено: {cleaned}")

    print(f"  прочитано {read:,}, потеряно {lost:,}")
    print(f"  эвакуаций: {kept.height:,}")
    return kept


if __name__ == "__main__":
    table = build()
    print(f"строк: {table.height:,}, колонок: {len(table.columns)}")
