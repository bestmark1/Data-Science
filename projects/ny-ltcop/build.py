"""Сборка единицы решения двадцать второго кейса: жалоба в NY LTCOP.

Единица решения — строка выгрузки (`row_id`), детерминированно присваиваемая
по порядку `:id` из Socrata (в 13 колонках источника нет собственного ключа
жалобы; действие явно названо в допущениях формуляра, класс 13 журнала повторов).

Срок `deadline_at = complaint_date + 30 дней` зафиксирован до данных как
операционный ориентир NY long-term care (9 NYCRR § 6660.12 не задаёт жёсткого
законодательного лимита закрытия дела омбудсменом).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "data" / "raw" / "ny_ltcop_2022_2023.csv"

FORMAT = "%Y-%m-%dT%H:%M:%S%.f"
MOMENTS = ("complaint_date", "date_closed")
HORIZON_DAYS = 30


def build() -> pl.DataFrame:
    """Собрать таблицу жалоб омбудсмену NY LTCOP."""
    frame = pl.read_csv(SOURCE, infer_schema_length=0).with_columns(
        [pl.col(name).str.to_datetime(FORMAT, strict=False) for name in MOMENTS]
    )
    read = frame.height

    kept = (
        frame.filter(pl.col("complaint_date").is_not_null())
        .with_row_index("__seq", offset=1)
        .with_columns(
            pl.format("ltcop-{}", pl.col("__seq").cast(pl.String).str.zfill(6)).alias("row_id"),
            (pl.col("complaint_date") + pl.duration(days=HORIZON_DAYS)).alias("deadline_at"),
        )
        .drop("__seq")
    )
    lost = read - kept.height

    print(f"  прочитано {read:,}, потеряно {lost:,}")
    print(f"  жалоб: {kept.height:,}")
    return kept


if __name__ == "__main__":
    table = build()
    print(f"строк: {table.height:,}, колонок: {len(table.columns)}")
