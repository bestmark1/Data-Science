"""Тесты функций релиза v1.1.0: кластерный bootstrap, blind_reserve N3, лёгкий wheel."""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from tests.harness import context_for
from tests.test_project import FORM as BASE_PROJECT_FORM

import dsx
from dsx.checks.base import Context
from dsx.checks.drift import FeatureShiftInReserve, TargetRateStationarity
from dsx.evals.case import Finding
from dsx.evals.registry import BY_ID
from dsx.label import LABEL
from dsx.measure import (
    BaselineRule,
    Costs,
    RuleKind,
    Unmeasured,
    measure_against_baseline,
    measure_contrast,
)
from dsx.policy import Blocked
from dsx.project import ProjectForm
from dsx.runner import RESERVE, run
from dsx.samples import Extent, Purpose, SampleLedger

# --- 1. Кластерный парный bootstrap в measure_contrast / measure_against_baseline ---


def _clustered_frame(n_clusters: int = 24, per_cluster: int = 40, seed: int = 123) -> pl.DataFrame:
    """Мир с выраженным кластерным эффектом (один объект — много решений)."""
    rng = np.random.default_rng(seed)
    ids: list[str] = []
    clusters: list[str] = []
    labels: list[int] = []
    left_scores: list[float] = []
    right_scores: list[float] = []

    row_id = 0
    for c in range(n_clusters):
        # В половине кластеров модель A заметно сильнее, в части — почти равна B.
        cluster_edge = rng.normal(0.35, 0.45)
        for _ in range(per_cluster):
            z = rng.normal(0.0, 1.0)
            p_true = 1.0 / (1.0 + np.exp(-z))
            y = int(rng.random() < p_true)
            logit_left = z + cluster_edge * (y - 0.5)
            s_left = float(np.clip(1.0 / (1.0 + np.exp(-logit_left)), 0.01, 0.99))
            s_right = float(np.clip(1.0 / (1.0 + np.exp(-0.5 * z)), 0.01, 0.99))
            ids.append(f"r-{row_id}")
            clusters.append(f"facility-{c:02d}")
            labels.append(y)
            left_scores.append(s_left)
            right_scores.append(s_right)
            row_id += 1

    return pl.DataFrame(
        {
            "entity_id": ids,
            "facility_id": clusters,
            LABEL: pl.Series(labels, dtype=pl.Int8),
            "left": left_scores,
            "right": right_scores,
        }
    )


def _ledger_for(frame: pl.DataFrame, sample: str = RESERVE) -> SampleLedger:
    sl = SampleLedger()
    sl.declare_features(["left", "right"])
    sl.register(
        sample,
        Extent(
            units=frozenset(frame["entity_id"].to_list()),
            since=dt.datetime(2024, 1, 1),
            until=dt.datetime(2024, 6, 1),
        ),
        frame=frame,
    )
    return sl


def test_cluster_bootstrap_is_wider_under_intracluster_correlation_and_order_invariant() -> None:
    frame = _clustered_frame(n_clusters=24, per_cluster=40, seed=123)

    row_contrast = measure_contrast(
        _ledger_for(frame), RESERVE, frame["left"], frame["right"], "A", "B"
    )
    cluster_contrast = measure_contrast(
        _ledger_for(frame),
        RESERVE,
        frame["left"],
        frame["right"],
        "A",
        "B",
        cluster="facility_id",
    )

    assert cluster_contrast.left == pytest.approx(row_contrast.left)
    assert cluster_contrast.right == pytest.approx(row_contrast.right)
    assert cluster_contrast.cluster == "facility_id"
    assert cluster_contrast.clusters == 24
    assert (cluster_contrast.high - cluster_contrast.low) > (row_contrast.high - row_contrast.low)
    assert (
        "кластерный bootstrap по 'facility_id': 24 кластеров" in cluster_contrast.report_section()
    )

    # Перестановка строк таблицы не должна менять точечные значения, а при
    # выравнивании по ID кластерный интервал воспроизводится детерминированно.
    rng = np.random.default_rng(99)
    perm = rng.permutation(frame.height)
    left_df = pl.DataFrame(
        {"entity_id": frame["entity_id"].gather(perm), "score": frame["left"].gather(perm)}
    )
    right_df = pl.DataFrame(
        {"entity_id": frame["entity_id"].gather(perm), "score": frame["right"].gather(perm)}
    )
    aligned_contrast = measure_contrast(
        _ledger_for(frame),
        RESERVE,
        left_df,
        right_df,
        "A",
        "B",
        on="entity_id",
        cluster="facility_id",
    )
    assert aligned_contrast.low == pytest.approx(cluster_contrast.low)
    assert aligned_contrast.high == pytest.approx(cluster_contrast.high)


def test_cluster_bootstrap_in_measure_against_baseline_and_costs() -> None:
    frame = _clustered_frame(n_clusters=20, per_cluster=30, seed=7)
    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)
    costs = Costs(false_positive=1.0, false_negative=3.0)

    verdict = measure_against_baseline(
        _ledger_for(frame),
        RESERVE,
        frame["left"],
        rule,
        costs=costs,
        cluster="facility_id",
    )

    assert verdict.cluster == "facility_id"
    assert verdict.clusters == 20
    assert not isinstance(verdict.ranking, Unmeasured)
    assert not isinstance(verdict.brier, Unmeasured)
    assert verdict.benefit is not None and not isinstance(verdict.benefit, Unmeasured)
    assert "кластерный bootstrap по 'facility_id': 20 кластеров" in verdict.report_section()


def test_cluster_validation_rejects_bad_inputs_before_burning_reserve() -> None:
    frame = _clustered_frame(n_clusters=6, per_cluster=20, seed=5)
    sl = _ledger_for(frame)
    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)

    for bad_cluster in ("missing_col", LABEL, "", 123):
        with pytest.raises(ValueError):
            measure_against_baseline(
                sl, RESERVE, frame["left"], rule, cluster=bad_cluster  # type: ignore[arg-type]
            )
        assert not sl.was_measured(RESERVE)

    # Пустой кластер на наблюдаемой строке отвергается до списания
    null_frame = frame.with_columns(
        pl.when(pl.arange(0, frame.height) == 0)
        .then(None)
        .otherwise(pl.col("facility_id"))
        .alias("facility_id")
    )
    sl_null = _ledger_for(null_frame)
    with pytest.raises(ValueError, match="пустые значения"):
        measure_contrast(
            sl_null,
            RESERVE,
            null_frame["left"],
            null_frame["right"],
            "A",
            "B",
            cluster="facility_id",
        )
    assert not sl_null.was_measured(RESERVE)

    # Вложенный тип кластера (List) отвергается до списания
    nested_frame = frame.with_columns(pl.lit([1, 2]).alias("bad_cluster"))
    sl_nested = _ledger_for(nested_frame)
    with pytest.raises(ValueError, match="не подходит"):
        measure_against_baseline(
            sl_nested, RESERVE, nested_frame["left"], rule, cluster="bad_cluster"
        )
    assert not sl_nested.was_measured(RESERVE)


def test_single_cluster_returns_unmeasured() -> None:
    frame = _clustered_frame(n_clusters=1, per_cluster=60, seed=3)
    contrast = measure_contrast(
        _ledger_for(frame),
        RESERVE,
        frame["left"],
        frame["right"],
        "A",
        "B",
        cluster="facility_id",
    )
    assert contrast.reason is not None
    assert "меньше двух" in contrast.reason
    assert contrast.clusters == 1


# --- 2. blind_reserve: защита от утечки доли резерва через N3 ---------------


def _shifted_reserve_world_and_form() -> tuple[ProjectForm, pl.DataFrame]:
    """Чистый мир, где в резерве доля положительного класса резко сдвинута (~85%)."""
    base = BY_ID["clean-baseline"].build().main
    lo = base["decided_at"].min()
    reserve_from = lo + dt.timedelta(days=480)
    # В резерве смещаем event_at за deadline_on, чтобы почти все исходы стали 1
    shifted = base.with_columns(
        pl.when((pl.col("decided_at") >= reserve_from) & pl.col("event_at").is_not_null())
        .then(pl.col("deadline_on") + dt.timedelta(days=10))
        .otherwise(pl.col("event_at"))
        .alias("event_at")
    )
    form = ProjectForm(**yaml.safe_load(BASE_PROJECT_FORM))
    return form, shifted


def test_blind_reserve_hides_reserve_target_rate_until_after_measurement() -> None:
    form, frame = _shifted_reserve_world_and_form()

    # По умолчанию (исследовательский режим) N3 показывает сдвиг в резерве.
    open_result = run(form, frame)
    assert any(
        s.finding is Finding.NON_STATIONARY_TARGET and "РЕЗЕРВЕ" in s.detail
        for s in open_result.checks.signals
    )

    # В режиме blind_reserve=True доля резерва НЕ раскрывается до измерения.
    blind_result = run(form, frame, blind_reserve=True)
    assert not any(
        s.finding is Finding.NON_STATIONARY_TARGET and "РЕЗЕРВЕ" in s.detail
        for s in blind_result.checks.signals
    )
    assert "в РЕЗЕРВЕ" not in blind_result.study.render()

    # До измерения резерва пост-диагностика заблокирована P1.
    with pytest.raises(Blocked, match="P1"):
        blind_result.check_reserve_target_rate()

    # После фиксации входов и итогового измерения диагностика открывается.
    blind_result.uses(["lead_days"])
    n_res = blind_result.split.reserved_rows
    measure_against_baseline(
        blind_result.samples,
        RESERVE,
        pl.Series(np.full(n_res, 0.2)),
        BaselineRule(kind=RuleKind.CONSTANT, constant=0.2),
    )

    post_signals = blind_result.check_reserve_target_rate()
    assert any(
        s.finding is Finding.NON_STATIONARY_TARGET and "РЕЗЕРВЕ" in s.detail
        for s in post_signals
    )
    assert any(
        a.sample == RESERVE and a.purpose is Purpose.AUDIT for a in blind_result.samples.accesses
    )


def test_blind_reserve_masks_trend_beyond_last_window_but_keeps_n19_active() -> None:
    ctx = context_for(BY_ID["reserve-discrete-mode-shift"])
    blind_ctx = Context(
        ctx.world,
        ctx.outcome,
        ctx.task,
        ctx.split,
        ctx.observed_until,
        blind_reserve=True,
    )
    # N19 читает только признаки резерва и продолжает ловить сдвиг в blind_reserve=True.
    n19 = FeatureShiftInReserve().run(blind_ctx)
    assert [s.finding for s in n19] == [Finding.FEATURE_SHIFT_IN_RESERVE]

    # В N3 при монотонном тренде фраза за последним окном не раскрывает долю резерва.
    rng = np.random.default_rng(7)
    base_ctx = context_for(BY_ID["clean-baseline"])
    for part, rate in zip(base_ctx.split.parts, [0.056, 0.065, 0.076], strict=False):
        labels = (rng.random(6000) < rate).astype("int8")
        part.evaluate = pl.DataFrame({LABEL: labels, "__outcome_reason": ["observed"] * 6000})
    trend_ctx = Context(
        base_ctx.world,
        base_ctx.outcome,
        base_ctx.task,
        base_ctx.split,
        base_ctx.observed_until,
        blind_reserve=True,
    )
    signals = TargetRateStationarity().run(trend_ctx)
    trend = next(s.detail for s in signals if "однонаправленно" in s.detail)
    assert "blind_reserve=True" in trend
    assert "РАЗВЕРНУЛОСЬ" not in trend
    assert "направление продолжается" not in trend


# --- 3. Облегчённые зависимости ядра и версия 1.1.0 -------------------------


def test_core_dependencies_are_minimal_and_version_is_1_1_0() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = {
        d.split(">=")[0].split("==")[0].strip().lower() for d in data["project"]["dependencies"]
    }
    assert deps == {"numpy", "polars", "pydantic", "pyyaml", "scikit-learn"}
    assert dsx.__version__ == data["project"]["version"] == "1.1.0"
