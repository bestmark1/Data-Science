"""Обучение и парное сравнение кейса 21: `TabPFN v3.5` против `LightGBM 4.7.0`.

Все параметры, предобработка, метрика (`roc_auc`), минимальное улучшение
(`δ = 0.01`), порядок измерения и политика отказов (`on_failure`) зафиксированы
в блоке `challenger:` опечатанной пре-регистрации `docs/prereg-case-21.md` §3в.

Подбора гиперпараметров нет ни у кого (`tuning: none`). Итоговый резерв
расходуется ровно один раз через `dsx.measure.measure_contrast`.

Изоляция по процессам (`--worker lgbm` и `--worker tabpfn`): на macOS arm64
совместная загрузка `lightgbm` и `torch` в одном процессе сталкивает две копии
`libomp.dylib` (`OMP: Error #179` / deadlock в `torch.linalg.qr`). Запуск
каждой модели в чистом дочернем процессе полностью устраняет конфликт без
изменения настроек и данных.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from dsx.label import LABEL
from dsx.measure import (
    BaselineRule,
    Prediction,
    RuleKind,
    discrimination,
    measure_contrast,
    segment_bias,
    segment_section,
    stability_across_windows,
)
from dsx.policy import OverrideLedger
from dsx.project import load
from dsx.runner import RESERVE, run
from dsx.samples import Purpose

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protocol.preflight import guarded  # noqa: E402

PREREG = ROOT / "docs" / "prereg-case-21.md"

_spec = importlib.util.spec_from_file_location("build", PROJECT / "build.py")
_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build)

FEATURES = [
    "vehicle_type",
    "vehicle_make",
    "vehicle_model",
    "vehicle_year",
    "vehicle_color",
    "storage_lot",
    "extended_hold",
    "towing_fee",
    "towed_miles_fee",
    "winch_fee",
]
"""Десять объявленных признаков роли `feature` на момент прибытия `gate_arrived_date`.
Причина наблюдения `tow_type` и пост-приёмные сборы в матрицу не входят."""

LGBM_SETTINGS = {
    "objective": "binary",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "min_child_samples": 200,
    "verbose": -1,
    "deterministic": True,
    "seed": 20261204,
}

TABPFN_SETTINGS = {
    "n_estimators": 8,
    "auto_scale_n_estimators": False,
    "device": "mps",
    "fit_mode": "fit_preprocessors",
    "memory_saving_mode": "auto",
    "ignore_pretraining_limits": True,
    "balance_probabilities": False,
    "n_preprocessing_jobs": 1,
    "random_state": 20261204,
}

MIN_IMPROVEMENT = 0.01
SEGMENTS = ["storage_lot", "vehicle_type", "extended_hold"]


def ledger() -> OverrideLedger:
    """Обходы с причинами. Каждый — явное решение, не умолчание."""
    overrides = OverrideLedger()
    overrides.override(
        "N14",
        reason="группового уровня в доступных колонках нет. Ядро называет кандидатами "
        "цвет (58), марку (93) и модель (583) автомобиля — это справочные КАТЕГОРИИ "
        "транспортных средств, а не группы владельцев. Настоящий идентификатор машины "
        "(VIN и номерной знак) исключён при скачивании как персональные сведения",
        author="автор",
    )
    return overrides


def category_map(train: pl.DataFrame) -> dict[str, list]:
    """Словарь категорий строится СТРОГО по обучающей части окна (без подглядывания)."""
    return {
        name: sorted(train[name].unique().drop_nulls().to_list())
        for name in FEATURES
        if not train[name].dtype.is_numeric()
    }


def prepare(frame: pl.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    data: dict[str, object] = {}
    for name in FEATURES:
        column = frame[name]
        if name in categories:
            data[name] = pd.Categorical(column.to_list(), categories=categories[name])
        else:
            data[name] = column.cast(pl.Float64, strict=False).to_numpy()
    return pd.DataFrame(data)


def _run_worker(
    kind: str,
    train: pl.DataFrame,
    targets: dict[str, pl.DataFrame],
    categories: dict[str, list],
) -> tuple[dict[str, np.ndarray], str]:
    """Обучить модель и получить прогнозы в чистом дочернем процессе."""
    with tempfile.TemporaryDirectory(prefix=f"dsx_{kind}_") as tmp:
        work = Path(tmp)
        train.select([*FEATURES, LABEL]).write_parquet(work / "train.parquet")
        for name, frame in targets.items():
            frame.select(FEATURES).write_parquet(work / f"target_{name}.parquet")
        (work / "meta.json").write_text(
            json.dumps({"categories": categories, "targets": list(targets)}, ensure_ascii=False),
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            kind,
            "--workdir",
            str(work),
        ]
        subprocess.run(cmd, check=True)
        info = json.loads((work / "result.json").read_text(encoding="utf-8"))
        preds = {name: np.load(work / f"pred_{name}.npy") for name in targets}
        return preds, str(info["device"])


def _worker_main(kind: str, work: Path) -> int:
    meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
    categories: dict[str, list] = meta["categories"]
    target_names: list[str] = meta["targets"]

    train = pl.read_parquet(work / "train.parquet")
    x_train = prepare(train, categories)
    y_train = train[LABEL].to_numpy()

    if kind == "lgbm":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(**LGBM_SETTINGS)
        model.fit(x_train, y_train)
        for name in target_names:
            x_t = prepare(pl.read_parquet(work / f"target_{name}.parquet"), categories)
            np.save(work / f"pred_{name}.npy", model.predict_proba(x_t)[:, 1])
        device_used = "cpu"
    elif kind == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        from tabpfn.errors import TabPFNMPSOutOfMemoryError

        def _fit_and_predict(settings: dict) -> dict[str, np.ndarray]:
            clf = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, **settings)
            clf.fit(x_train, y_train)
            out: dict[str, np.ndarray] = {}
            for name in target_names:
                x_t = prepare(pl.read_parquet(work / f"target_{name}.parquet"), categories)
                out[name] = clf.predict_proba(x_t)[:, 1]
            return out

        try:
            preds = _fit_and_predict(TABPFN_SETTINGS)
            device_used = "mps"
        except TabPFNMPSOutOfMemoryError:
            preds = _fit_and_predict({**TABPFN_SETTINGS, "device": "cpu"})
            device_used = "cpu (fallback после TabPFNMPSOutOfMemoryError)"
        for name, arr in preds.items():
            np.save(work / f"pred_{name}.npy", arr)
    else:
        raise ValueError(f"неизвестный воркер: {kind!r}")

    (work / "result.json").write_text(
        json.dumps({"device": device_used}, ensure_ascii=False), encoding="utf-8"
    )
    return 0


def classify_outcome(low: float, high: float, delta: float = MIN_IMPROVEMENT) -> str:
    """Четыре исхода правила «Претендент» (`AGENTS.md`)."""
    if low > delta:
        return f"преимущество претендента (low={low:+.4f} > δ={delta:.2f})"
    if 0.0 < low <= delta:
        extra = f", и high={high:+.4f} < δ" if high < delta else ""
        return f"положительное улучшение показано, превышение δ={delta:.2f} не показано{extra}"
    if low <= 0.0 <= high:
        extra = f" (при этом high={high:+.4f} < δ={delta:.2f})" if high < delta else ""
        return f"в пределах шума (интервал [{low:+.4f}; {high:+.4f}] накрывает ноль){extra}"
    return f"хуже действующего (high={high:+.4f} < 0)"


def _execute() -> int:
    form = load(PROJECT / "project.yaml")
    table = _build.build()
    result = run(form, table, PROJECT / "report", overrides=ledger())
    result.uses(FEATURES)
    print(result.summary())

    lines: list[str] = [
        "# Итог сравнения кейса 21: `TabPFN v3.5` против `LightGBM 4.7.0`",
        "",
        "## 1. Прогнозы по окнам (`w0`, `w1`, `w2`)",
        "",
        "| Окно | Обучение | Оценка (набл.) | Доля `+` | LightGBM ROC AUC "
        "| TabPFN v3.5 ROC AUC | Разница | Устройство TabPFN |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    reserve = result.samples.checkout(
        RESERVE, Purpose.AUDIT, "подготовка оценок TabPFN v3.5 и LightGBM на резерве"
    )
    last_name = result.split.parts[-1].name
    train_final_rows = 0
    lgbm_res_arr: np.ndarray | None = None
    tabpfn_res_arr: np.ndarray | None = None
    device_final = "mps"

    lgbm_window_preds: dict[str, Prediction] = {}
    tabpfn_window_preds: dict[str, Prediction] = {}

    print("\n=== ПРОГНОЗЫ ПО ОКНАМ (w0..w2) ===", flush=True)
    for part in result.split.parts:
        fit = result.samples.training(
            part.name, f"обучение LightGBM и TabPFN v3.5 на {part.name}.train"
        )
        train = fit.frame.filter(pl.col(LABEL).is_not_null())
        categories = category_map(train)

        test_frame = result.samples.checkout(
            part.name, Purpose.AUDIT, f"подготовка оценок на окне {part.name}"
        )
        targets = {"eval": test_frame}
        if part.name == last_name:
            targets["reserve"] = reserve
            train_final_rows = train.height

        print(
            f"  [{part.name}] train={train.height:,}, eval={test_frame.height:,} "
            f"(+ резерв={reserve.height:,})"
            if part.name == last_name
            else f"  [{part.name}] train={train.height:,}, eval={test_frame.height:,}",
            flush=True,
        )
        lgbm_preds, _ = _run_worker("lgbm", train, targets, categories)
        tabpfn_preds, device_used = _run_worker("tabpfn", train, targets, categories)

        lgbm_w = lgbm_preds["eval"]
        tabpfn_w = tabpfn_preds["eval"]
        lgbm_window_preds[part.name] = Prediction(scores=pl.Series("lgbm", lgbm_w), fit=fit)
        tabpfn_window_preds[part.name] = Prediction(scores=pl.Series("tabpfn", tabpfn_w), fit=fit)
        if part.name == last_name:
            lgbm_res_arr = lgbm_preds["reserve"]
            tabpfn_res_arr = tabpfn_preds["reserve"]
            device_final = device_used

        observed = test_frame.with_columns(
            pl.Series("__lgbm", lgbm_w),
            pl.Series("__tabpfn", tabpfn_w),
        ).filter(pl.col(LABEL).is_not_null())
        y_obs = observed[LABEL].to_numpy()
        auc_lgbm = discrimination(observed["__lgbm"].to_numpy(), y_obs)
        auc_tabpfn = discrimination(observed["__tabpfn"].to_numpy(), y_obs)
        diff = auc_tabpfn - auc_lgbm
        print(
            f"  {part.name}: train={train.height:,}, obs={observed.height:,}, "
            f"LightGBM={auc_lgbm:.4f}, TabPFN={auc_tabpfn:.4f}, diff={diff:+.4f} ({device_used})",
            flush=True,
        )
        lines.append(
            f"| {part.name} | {train.height:,} | {observed.height:,} | {y_obs.mean():.1%} | "
            f"{auc_lgbm:.4f} | {auc_tabpfn:.4f} | {diff:+.4f} | {device_used} |"
        )

    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.65)
    stab_lgbm = stability_across_windows(
        result.samples,
        lgbm_window_preds,
        rule,
        decision="проверка устойчивости LightGBM по окнам w0..w2 против постоянного правила",
    )
    print("\n=== УСТОЙЧИВОСТЬ ПО ОКНАМ (LightGBM vs constant 0.65, DS-010 provenance) ===")
    print(stab_lgbm.report_section(), flush=True)

    stab_tabpfn = stability_across_windows(
        result.samples,
        tabpfn_window_preds,
        rule,
        decision="проверка устойчивости TabPFN v3.5 по окнам w0..w2 против постоянного правила",
    )
    print("\n=== УСТОЙЧИВОСТЬ ПО ОКНАМ (TabPFN v3.5 vs constant 0.65, DS-010 provenance) ===")
    print(stab_tabpfn.report_section(), flush=True)

    assert lgbm_res_arr is not None
    assert tabpfn_res_arr is not None
    lgbm_res = pl.Series("lgbm", lgbm_res_arr)
    tabpfn_res = pl.Series("tabpfn", tabpfn_res_arr)

    print("\n=== ИТОГОВОЕ ПАРНОЕ СРАВНЕНИЕ НА РЕЗЕРВЕ (ОДИН CHECKOUT) ===", flush=True)
    contrast = measure_contrast(
        result.samples,
        RESERVE,
        tabpfn_res,
        lgbm_res,
        left_name="TabPFN v3.5",
        right_name="LightGBM 4.7.0",
        decision="итоговое парное сравнение претендента и действующего на резерве (§3в)",
    )
    outcome_text = classify_outcome(contrast.low, contrast.high, MIN_IMPROVEMENT)
    print(f"  строк с наблюдаемым исходом: {contrast.rows:,}")
    print(f"  TabPFN v3.5 ROC AUC:     {contrast.left:.4f} (устройство: {device_final})")
    print(f"  LightGBM 4.7.0 ROC AUC:  {contrast.right:.4f}")
    print(f"  разница (TabPFN - LGBM): {contrast.difference:+.4f}")
    print(f"  95% парный bootstrap CI: [{contrast.low:+.4f}; {contrast.high:+.4f}] (400 повторов)")
    print(f"  исход по правилу (δ={MIN_IMPROVEMENT:.2f}): {outcome_text}")

    print("\n=== СМЕЩЕНИЕ ПО СЕГМЕНТАМ НА РЕЗЕРВЕ (LightGBM) ===")
    seg_lgbm = segment_section(segment_bias(reserve, lgbm_res, SEGMENTS, min_rows=100))
    print(seg_lgbm)

    print("\n=== СМЕЩЕНИЕ ПО СЕГМЕНТАМ НА РЕЗЕРВЕ (TabPFN v3.5) ===")
    seg_tabpfn = segment_section(segment_bias(reserve, tabpfn_res, SEGMENTS, min_rows=100))
    print(seg_tabpfn)

    lines += [
        "",
        "### Устойчивость по окнам (проверка происхождения `DS-010`)",
        "",
        "#### LightGBM 4.7.0",
        "",
        stab_lgbm.report_section(),
        "",
        "#### TabPFN v3.5",
        "",
        stab_tabpfn.report_section(),
        "",
        "## 2. Итоговое парное сравнение на резерве (`measure_contrast`, один checkout)",
        "",
        f"- Обучающая выборка: `{last_name}.train` "
        f"({train_final_rows:,} наблюдаемых строк, признаков {len(FEATURES)}).",
        f"- Резерв (`2024-10-01..2025-07-01`): {contrast.rows:,} строк с наблюдаемым исходом.",
        f"- **`TabPFN v3.5`** (`tabpfn 10.3.0`, устройство `{device_final}`): "
        f"ROC AUC **`{contrast.left:.4f}`**.",
        f"- **`LightGBM 4.7.0`**: ROC AUC **`{contrast.right:.4f}`**.",
        f"- **Парная разница (`TabPFN - LightGBM`):** **`{contrast.difference:+.4f}`**, "
        "95% перцентильный bootstrap-интервал (400 повторов, `seed=20260101`): "
        f"**`[{contrast.low:+.4f}; {contrast.high:+.4f}]`**.",
        f"- **Исход правила «Претендент» (`δ = {MIN_IMPROVEMENT:.2f}`):** {outcome_text}.",
        "",
        "## 3. Смещение по сегментам на резерве (`min_rows = 100`)",
        "",
        "### LightGBM 4.7.0",
        "",
        seg_lgbm,
        "",
        "### TabPFN v3.5",
        "",
        seg_tabpfn,
        "",
    ]
    out_path = PROJECT / "report" / "measured.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nотчёт сохранён: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Кейс 21: TabPFN v3.5 против LightGBM 4.7.0")
    parser.add_argument("--worker", choices=("lgbm", "tabpfn"), default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()
    if args.worker is not None:
        assert args.workdir is not None
        return _worker_main(args.worker, args.workdir)
    return guarded(PROJECT, PREREG, _execute)


if __name__ == "__main__":
    raise SystemExit(main())
