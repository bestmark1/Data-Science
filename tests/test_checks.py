"""Проверки контракта против набора кейсов (этап 2)."""

from __future__ import annotations

import pytest

from dsx.checks import CONTRACT_CHECKS, Context, run_checks
from dsx.evals.registry import ALL, BY_ID, NEGATIVE_CONTROLS
from dsx.policy import OverrideLedger
from dsx.task import OutcomeTiming, Premise, TargetKind, TaskSpec

TASK = TaskSpec(
    target_kind=TargetKind.BINARY,
    outcome_timing=OutcomeTiming.DELAYED,
    has_process=True,
    is_stream=True,
)
CONTRACT_REQUIREMENTS = frozenset(c.requirement for c in CONTRACT_CHECKS)
COVERED = frozenset(f for c in CONTRACT_CHECKS for f in c.detects)


def report_for(bundle, task: TaskSpec = TASK, ledger: OverrideLedger | None = None):
    return run_checks(list(CONTRACT_CHECKS), Context(bundle.build(), bundle.outcome, task), ledger)


@pytest.mark.parametrize("bundle", NEGATIVE_CONTROLS, ids=lambda b: b.id)
def test_no_contract_alarm_on_clean_worlds(bundle) -> None:
    """Ложная тревога на чистом мире хуже пропуска: ей перестают верить."""
    assert report_for(bundle).findings & COVERED == frozenset()


@pytest.mark.parametrize(
    "bundle",
    [b for b in ALL if b.case.expectation.caught_by & CONTRACT_REQUIREMENTS],
    ids=lambda b: b.id,
)
def test_contract_checks_catch_what_they_claim(bundle) -> None:
    found = report_for(bundle).findings & COVERED

    assert found == bundle.case.expectation.findings & COVERED


def test_lying_declaration_is_not_caught_by_contract_checks() -> None:
    """Проверка деклараций читает то же ложное утверждение и бессильна.

    Кейс существует, чтобы это ограничение было зафиксировано, а не забыто.
    """
    bundle = BY_ID["feature-falsely-declared-available"]

    assert "N6" in bundle.case.expectation.caught_by
    assert not bundle.case.expectation.caught_by & CONTRACT_REQUIREMENTS
    assert report_for(bundle).findings & COVERED == frozenset()


def test_blocking_signals_are_marked_as_such() -> None:
    signals = report_for(BY_ID["outcome-component-as-feature"]).blocking

    assert signals and all(s.blocking for s in signals)


def test_recorded_override_downgrades_a_block_to_a_warning() -> None:
    ledger = OverrideLedger()
    ledger.override("C6", reason="компонент исхода используется осознанно", author="автор")

    report = report_for(BY_ID["outcome-component-as-feature"], ledger=ledger)

    assert report.blocking == []
    assert report.findings, "сигнал не должен исчезать — он лишь перестаёт блокировать"


def test_override_appears_in_the_report() -> None:
    ledger = OverrideLedger()
    ledger.override("C6", reason="компонент исхода используется осознанно", author="автор")

    report = report_for(BY_ID["outcome-component-as-feature"], ledger=ledger)

    assert len(report.overrides) == 1
    assert report.overrides[0].requirement == "C6"


# --- предпосылки ----------------------------------------------------------


def test_checks_declare_their_premises() -> None:
    for check in CONTRACT_CHECKS:
        assert check.premises, f"{check.requirement} не объявила предпосылок"


def test_check_is_skipped_when_its_premise_is_unmet() -> None:
    """Проверка выключается вместе с предпосылкой, а не срабатывает вхолостую."""

    class OnlyForStreams:
        requirement = "N7"
        premises = frozenset({Premise.STREAM})
        detects = frozenset()

        def run(self, context):  # pragma: no cover - не должна вызываться
            raise AssertionError("проверка запустилась при невыполненной предпосылке")

    bundle = BY_ID["clean-baseline"]
    static_task = TaskSpec(
        target_kind=TargetKind.BINARY, outcome_timing=OutcomeTiming.DELAYED, is_stream=False
    )

    report = run_checks([OnlyForStreams()], Context(bundle.build(), bundle.outcome, static_task))

    assert [s.requirement for s in report.skipped] == ["N7"]


def test_skipped_check_names_the_unmet_premise() -> None:
    """Молча выключенная проверка неотличима от проверки, которая ничего не нашла."""

    class OnlyForProcess:
        requirement = "A5"
        premises = frozenset({Premise.PROCESS})
        detects = frozenset()

        def run(self, context):  # pragma: no cover
            return []

    bundle = BY_ID["clean-baseline"]
    task = TaskSpec(
        target_kind=TargetKind.BINARY, outcome_timing=OutcomeTiming.DELAYED, has_process=False
    )

    report = run_checks([OnlyForProcess()], Context(bundle.build(), bundle.outcome, task))

    assert "process" in str(report.skipped[0])


# --- сила связи при цензуре (ревью Кодекса) --------------------------------


def test_association_ignores_rows_without_a_label() -> None:
    """Пустая метка — не ноль. Считать её нулём значит выдумать наблюдение."""
    import polars as pl

    from dsx.checks.empirical import association

    values = pl.Series("x", list(range(100)))
    labels = pl.Series("y", [1] * 25 + [0] * 25 + [None] * 50, dtype=pl.Int8)

    value = association(values, labels)

    assert value is not None
    assert -0.5 <= value <= 0.5, f"связь вне обещанного диапазона: {value}"


def test_association_matches_when_nulls_are_removed_by_hand() -> None:
    import polars as pl

    from dsx.checks.empirical import association

    values = pl.Series("x", list(range(120)))
    labels = pl.Series("y", ([1, 0, None] * 40), dtype=pl.Int8)
    mask = labels.is_not_null()

    assert association(values, labels) == association(values.filter(mask), labels.filter(mask))


# --- сдвиг распределения признаков в резерве (N19 / DS-013) -----------------


def test_n19_does_not_read_reserve_labels() -> None:
    """DS-013: N19 обязана работать без доступа к меткам резерва."""
    from tests.harness import context_for

    from dsx.checks.drift import FeatureShiftInReserve
    from dsx.evals.case import Finding
    from dsx.evals.registry import Bundle
    from dsx.evals.world import World, build_world
    from dsx.label import LABEL
    from dsx.roles import Availability, ColumnSpec, Role, Schema
    from dsx.split import SplitResult

    bundle = BY_ID["reserve-discrete-mode-shift"]
    ctx = context_for(bundle)
    assert ctx.split is not None and ctx.split.reserved is not None
    # Убираем метку из резерва полностью — проверка не должна её читать.
    labelless_reserve = ctx.split.reserved.drop(LABEL)
    blind_split = SplitResult(parts=ctx.split.parts, reserved=labelless_reserve)
    blind_ctx = Context(ctx.world, ctx.outcome, ctx.task, blind_split, ctx.observed_until)

    signals = FeatureShiftInReserve().run(blind_ctx)
    assert [s.finding for s in signals] == [Finding.FEATURE_SHIFT_IN_RESERVE]
    assert "tariff" in signals[0].detail

    # Высококардинальная колонка свободного текста (все значения уникальны) не
    # должна вызывать ложную тревогу по новым категориям.
    world = build_world()
    free_text = world.main.with_columns(world.main["entity_id"].alias("note_id"))
    schema = Schema(
        columns=[
            *world.schema.columns,
            ColumnSpec(
                name="note_id",
                role=Role.FEATURE,
                value_as_of="decided_at",
                availability=Availability.AT_DECISION,
                source_of_claim="тест",
            ),
        ]
    )
    clean_bundle = BY_ID["clean-baseline"]
    note_bundle = Bundle(
        case=clean_bundle.case,
        build=lambda: World(frames={**world.frames, "main": free_text}, schema=schema),
        outcome=clean_bundle.outcome,
    )
    assert FeatureShiftInReserve().run(context_for(note_bundle)) == []


def test_n19_handles_float_nan_without_false_alarm() -> None:
    """Регрессия P1: IEEE NaN в Float64 не должен давать ложный сигнал в N19."""
    import numpy as np
    import polars as pl
    from tests.harness import context_for

    from dsx.checks.drift import FeatureShiftInReserve
    from dsx.evals.registry import Bundle
    from dsx.evals.world import World, build_world
    from dsx.roles import Availability, ColumnSpec, Role, Schema
    from dsx.split import SplitResult

    world = build_world()
    rng = np.random.default_rng(77)
    vals = rng.uniform(0.0, 10.0, world.main.height).astype(np.float64)
    vals[rng.random(world.main.height) < 0.25] = np.nan

    frame = world.main.with_columns(pl.Series("has_nan", vals))
    schema = Schema(
        columns=[
            *world.schema.columns,
            ColumnSpec(
                name="has_nan",
                role=Role.FEATURE,
                value_as_of="decided_at",
                availability=Availability.AT_DECISION,
                source_of_claim="тест",
            ),
        ]
    )
    clean_bundle = BY_ID["clean-baseline"]
    nan_bundle = Bundle(
        case=clean_bundle.case,
        build=lambda: World(frames={**world.frames, "main": frame}, schema=schema),
        outcome=clean_bundle.outcome,
    )
    ctx = context_for(nan_bundle)
    assert ctx.split is not None and ctx.split.reserved is not None
    # Однооконный сплит: `already_incomparable` пуст, N19 проверяет `has_nan` напрямую.
    one_window_split = SplitResult(parts=[ctx.split.parts[-1]], reserved=ctx.split.reserved)
    one_ctx = Context(ctx.world, ctx.outcome, ctx.task, one_window_split, ctx.observed_until)
    assert FeatureShiftInReserve().run(one_ctx) == []
