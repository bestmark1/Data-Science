"""Обучение и парное сравнение кейса 22: `TabPFN v3.5` против `LightGBM 4.7.0`.

Все параметры, предобработка, метрика (`roc_auc`), минимальное улучшение
(`δ = 0.01`), кластерный парный bootstrap по `facility_id` (`repeats = 1000`,
`seed = 20261208`), порядок измерения и политика отказов (`on_failure`)
зафиксированы в блоке `challenger:` опечатанной пре-регистрации
`docs/prereg-case-22.md` §3в.

Подбора гиперпараметров нет ни у кого (`tuning: none`). Итоговый резерв
расходуется ровно один раз одним обращением `Purpose.MEASUREMENT`.

Изоляция по процессам (`--worker lgbm` и `--worker tabpfn`): на macOS arm64
совместная загрузка `lightgbm` и `torch` в одном процессе сталкивает две копии
`libomp.dylib` (`OMP: Error #179` / deadlock в `torch.linalg.qr`). Запуск
каждой модели в чистом дочернем процессе устраняет конфликт без изменения
настроек и данных.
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
    average_precision,
    brier_score,
    calibration_error,
    discrimination,
    log_loss,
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

PREREG = ROOT / "docs" / "prereg-case-22.md"

_spec = importlib.util.spec_from_file_location("build", PROJECT / "build.py")
_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build)

FEATURES = [
    "program",
    "facility_type",
    "county",
    "minor_code",
]
"""Четыре объявленных категориальных признака роли `feature` на момент
поступления жалобы `complaint_date`. Причина наблюдения `major_code`,
групповой ключ `facility_id` и пост-решенческие колонки в матрицу не входят."""

LGBM_SETTINGS = {
    "objective": "binary",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "min_child_samples": 200,
    "verbose": -1,
    "deterministic": True,
    "seed": 20261208,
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
    "random_state": 20261208,
}

MIN_IMPROVEMENT = 0.01
BOOTSTRAP_REPEATS = 1000
BOOTSTRAP_SEED = 20261208
SEGMENTS = ["program", "facility_type", "county"]


def ledger() -> OverrideLedger:
    """Обходы с причинами. Каждый — явное решение, не умолчание."""
    overrides = OverrideLedger()
    overrides.override(
        "N14",
        reason="в штате Нью-Йорк 959 лицензированных учреждений долговременного ухода "
        "присутствуют по обе стороны временного сплита (85-97% оценочных окон): жалобы "
        "на одни и те же дома престарелых поступают непрерывно. Расхождение верное и "
        "принимается как условие операционной задачи — прогноз делается по НОВОЙ жалобе "
        "на существующее учреждение, а групповая зависимость учтена кластерным bootstrap "
        "по facility_id в §3в",
        author="автор",
    )
    # N3 (non_stationary_target) НЕ обходится: доля закрытий за 30 дней просела
    # с 80.3% в окнах до 76.3% в резерве на фоне роста потока жалоб осенью 2023.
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


def cluster_paired_bootstrap(
    groups: np.ndarray,
    labels: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Парный кластерный перцентильный bootstrap разницы ROC AUC (left - right)."""
    unique_groups = sorted(set(groups.tolist()))
    buckets = [np.flatnonzero(groups == g) for g in unique_groups]
    n_clusters = len(buckets)
    rng = np.random.default_rng(seed)

    diffs: list[float] = []
    skipped = 0
    for _ in range(repeats):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([buckets[i] for i in chosen])
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            skipped += 1
            continue
        diffs.append(
            float(discrimination(left[idx], y_b) - discrimination(right[idx], y_b))
        )
    arr = np.asarray(diffs, dtype=np.float64)
    low, high = np.percentile(arr, [2.5, 97.5])
    return {
        "n_clusters": n_clusters,
        "valid_repeats": int(arr.size),
        "skipped": skipped,
        "low": float(low),
        "high": float(high),
    }


def row_paired_bootstrap(
    labels: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Справочный строчный парный bootstrap на том же кадре резерва."""
    n = labels.size
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    skipped = 0
    for _ in range(repeats):
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            skipped += 1
            continue
        diffs.append(
            float(discrimination(left[idx], y_b) - discrimination(right[idx], y_b))
        )
    arr = np.asarray(diffs, dtype=np.float64)
    low, high = np.percentile(arr, [2.5, 97.5])
    return {
        "valid_repeats": int(arr.size),
        "skipped": skipped,
        "low": float(low),
        "high": float(high),
    }


def _execute() -> int:
    form = load(PROJECT / "project.yaml")
    table = _build.build()
    result = run(form, table, PROJECT / "report", overrides=ledger())
    result.uses(FEATURES)
    print(result.summary())

    lines: list[str] = [
        "# Итог сравнения кейса 22: `TabPFN v3.5` против `LightGBM 4.7.0`",
        "",
        "## 1. Прогнозы по окнам (`w0`, `w1`, `w2`)",
        "",
        "| Окно | Обучение | Оценка (набл.) | Доля `+` | LightGBM ROC AUC "
        "| TabPFN v3.5 ROC AUC | Разница | Устройство TabPFN |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    reserve_audit = result.samples.checkout(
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
        cats = category_map(train)

        targets: dict[str, pl.DataFrame] = {"eval": part.evaluate}
        if part.name == last_name:
            targets["reserve"] = reserve_audit
            train_final_rows = train.height

        lgbm_preds, _ = _run_worker("lgbm", train, targets, cats)
        tabpfn_preds, device_used = _run_worker("tabpfn", train, targets, cats)

        lgbm_eval = lgbm_preds["eval"]
        tabpfn_eval = tabpfn_preds["eval"]
        lgbm_window_preds[part.name] = Prediction(
            scores=pl.Series("lgbm", lgbm_eval), fit=fit
        )
        tabpfn_window_preds[part.name] = Prediction(
            scores=pl.Series("tabpfn", tabpfn_eval), fit=fit
        )

        if part.name == last_name:
            lgbm_res_arr = lgbm_preds["reserve"]
            tabpfn_res_arr = tabpfn_preds["reserve"]
            device_final = device_used

        mask = part.evaluate[LABEL].is_not_null().to_numpy()
        y_ev = part.evaluate[LABEL].to_numpy()[mask].astype(np.int64)
        l_auc = discrimination(lgbm_eval[mask], y_ev)
        t_auc = discrimination(tabpfn_eval[mask], y_ev)
        diff = t_auc - l_auc
        pos_rate = float(y_ev.mean())
        print(
            f"  {part.name}: train={train.height:,}, eval_obs={int(mask.sum()):,}, "
            f"pos={pos_rate:.1%}, LightGBM={l_auc:.4f}, TabPFN={t_auc:.4f} "
            f"(diff={diff:+.4f}, device={device_used})",
            flush=True,
        )
        lines.append(
            f"| {part.name} | {train.height:,} | {int(mask.sum()):,} | {pos_rate:.1%} "
            f"| {l_auc:.4f} | {t_auc:.4f} | {diff:+.4f} | {device_used} |"
        )

    assert lgbm_res_arr is not None and tabpfn_res_arr is not None
    assert np.all(np.isfinite(lgbm_res_arr)), "неконечные оценки LightGBM на резерве"
    assert np.all(np.isfinite(tabpfn_res_arr)), "неконечные оценки TabPFN на резерве"

    # Проверка устойчивости по окнам (N7 / DS-010) относительно постоянного правила w2.evaluate
    last_rate = float(
        result.split.parts[-1].evaluate.filter(pl.col(LABEL).is_not_null())[LABEL].mean()
    )
    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=last_rate)
    lgbm_stab = stability_across_windows(
        result.samples,
        lgbm_window_preds,
        rule,
        decision="проверка устойчивости LightGBM по окнам w0..w2 против постоянного правила",
    )
    tabpfn_stab = stability_across_windows(
        result.samples,
        tabpfn_window_preds,
        rule,
        decision="проверка устойчивости TabPFN v3.5 по окнам w0..w2 против постоянного правила",
    )

    # ИТОГОВОЕ ИЗМЕРЕНИЕ НА РЕЗЕРВЕ: РОВНО ОДИН Purpose.MEASUREMENT checkout!
    reserve_meas = result.samples.checkout(
        RESERVE,
        Purpose.MEASUREMENT,
        "итоговое парное сравнение TabPFN v3.5 против LightGBM 4.7.0 "
        "(кластерный bootstrap по facility_id)",
    )
    result.samples.require_features()

    mask_r = reserve_meas[LABEL].is_not_null().to_numpy()
    y_r = reserve_meas[LABEL].to_numpy()[mask_r].astype(np.int64)
    g_r = reserve_meas["facility_id"].to_numpy()[mask_r]
    t_r = tabpfn_res_arr[mask_r].astype(np.float64)
    l_r = lgbm_res_arr[mask_r].astype(np.float64)

    t_auc_r = float(discrimination(t_r, y_r))
    l_auc_r = float(discrimination(l_r, y_r))
    diff_r = t_auc_r - l_auc_r

    cluster_ci = cluster_paired_bootstrap(g_r, y_r, t_r, l_r)
    row_ci = row_paired_bootstrap(y_r, t_r, l_r)
    verdict_text = classify_outcome(float(cluster_ci["low"]), float(cluster_ci["high"]))

    t_ap = float(average_precision(t_r, y_r))
    l_ap = float(average_precision(l_r, y_r))
    t_brier = float(brier_score(t_r, y_r))
    l_brier = float(brier_score(l_r, y_r))
    t_ll = float(log_loss(t_r, y_r))
    l_ll = float(log_loss(l_r, y_r))
    t_ece = float(calibration_error(t_r, y_r))
    l_ece = float(calibration_error(l_r, y_r))
    obs_rate = float(y_r.mean())

    print("\n=== ИТОГОВОЕ ПАРНОЕ СРАВНЕНИЕ НА РЕЗЕРВЕ (КЛАСТЕРНЫЙ BOOTSTRAP) ===")
    print(f"  строк набл.: {y_r.size:,}, уникальных facility_id: {cluster_ci['n_clusters']:,}")
    print(f"  доля положительного класса в резерве: {obs_rate:.2%}")
    print(
        f"  TabPFN v3.5 ROC AUC: {t_auc_r:.4f} (PR-AUC={t_ap:.4f}, Brier={t_brier:.4f}, "
        f"LogLoss={t_ll:.4f}, ECE={t_ece:.4f}, mean_pred={t_r.mean():.4f})"
    )
    print(
        f"  LightGBM    ROC AUC: {l_auc_r:.4f} (PR-AUC={l_ap:.4f}, Brier={l_brier:.4f}, "
        f"LogLoss={l_ll:.4f}, ECE={l_ece:.4f}, mean_pred={l_r.mean():.4f})"
    )
    print(
        f"  Разница (TabPFN - LightGBM): {diff_r:+.4f} "
        f"кластерный 95% CI [{cluster_ci['low']:+.4f}; {cluster_ci['high']:+.4f}] "
        f"(повторов {cluster_ci['valid_repeats']}/{BOOTSTRAP_REPEATS}, "
        f"пропущено {cluster_ci['skipped']})"
    )
    print(
        f"  Справочно строчный 95% CI:   [{row_ci['low']:+.4f}; {row_ci['high']:+.4f}]"
    )
    print(f"  Исход правила «Претендент» (δ={MIN_IMPROVEMENT:.2f}): {verdict_text}")

    t_series = pl.Series("tabpfn", tabpfn_res_arr)
    l_series = pl.Series("lgbm", lgbm_res_arr)
    seg_lgbm = segment_section(segment_bias(reserve_meas, l_series, SEGMENTS, min_rows=100))
    seg_tabpfn = segment_section(segment_bias(reserve_meas, t_series, SEGMENTS, min_rows=100))

    lines.extend(
        [
            "",
            "## 2. Итоговое измерение на резерве (`2023-09-01 .. 2024-01-01`)",
            "",
            f"- Обучение: `{last_name}.train` ({train_final_rows:,} строк, "
            "4 категориальных признака, `tuning: none`).",
            f"- Резерв: {y_r.size:,} наблюдаемых строк, "
            f"**{cluster_ci['n_clusters']:,} уникальных учреждений `facility_id`**, "
            f"доля `+` = {obs_rate:.2%}.",
            f"- Устройство `TabPFN v3.5`: `{device_final}`.",
            f"- **`TabPFN v3.5` ROC AUC:** `{t_auc_r:.4f}` | PR-AUC `{t_ap:.4f}` | "
            f"Brier `{t_brier:.4f}` | LogLoss `{t_ll:.4f}` | ECE `{t_ece:.4f}` | "
            f"mean_pred `{t_r.mean():.4f}` (bias `{t_r.mean() - obs_rate:+.4f}`)",
            f"- **`LightGBM 4.7.0` ROC AUC:** `{l_auc_r:.4f}` | PR-AUC `{l_ap:.4f}` | "
            f"Brier `{l_brier:.4f}` | LogLoss `{l_ll:.4f}` | ECE `{l_ece:.4f}` | "
            f"mean_pred `{l_r.mean():.4f}` (bias `{l_r.mean() - obs_rate:+.4f}`)",
            f"- **Парная разница (TabPFN − LightGBM):** `{diff_r:+.4f}`, "
            "**кластерный 95% CI по `facility_id`:** "
            f"`[{cluster_ci['low']:+.4f}; {cluster_ci['high']:+.4f}]` "
            f"({cluster_ci['valid_repeats']}/{BOOTSTRAP_REPEATS} повторов, "
            f"пропущено {cluster_ci['skipped']}, `seed={BOOTSTRAP_SEED}`).",
            "- **Справочно строчный 95% CI (на том же единственном checkout):** "
            f"`[{row_ci['low']:+.4f}; {row_ci['high']:+.4f}]`.",
            f"- **Исход правила «Претендент» (`δ = {MIN_IMPROVEMENT:.2f}`):** {verdict_text}.",
            "",
            "## 3. Устойчивость по окнам (N7 / DS-010)",
            "",
            "### LightGBM 4.7.0",
            "",
            lgbm_stab.report_section(),
            "",
            "### TabPFN v3.5",
            "",
            tabpfn_stab.report_section(),
            "",
            "## 4. Смещение по сегментам на резерве",
            "",
            "### LightGBM 4.7.0",
            "",
            seg_lgbm,
            "",
            "### TabPFN v3.5",
            "",
            seg_tabpfn,
            "",
            "## 5. Журнал расхода выборок",
            "",
            result.samples.report_section(),
            "",
        ]
    )

    out_path = PROJECT / "report" / "measured.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nотчёт: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("lgbm", "tabpfn"), default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()
    if args.worker is not None:
        assert args.workdir is not None
        return _worker_main(args.worker, args.workdir)
    return guarded(PROJECT, PREREG, _execute)


if __name__ == "__main__":
    raise SystemExit(main())
