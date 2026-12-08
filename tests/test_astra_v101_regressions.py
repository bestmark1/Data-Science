"""Регрессионные тесты на находки независимого аудита v1.0 (H1–H5, M1–M4, V1)."""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from pydantic import ValidationError
from tests.harness import context_for
from tests.test_project import FORM as BASE_PROJECT_FORM

import dsx
from dsx.checks.base import Context
from dsx.checks.drift import FeatureShiftInReserve
from dsx.checks.empirical import ImplausibleSeparation
from dsx.competing import compute_by_kind
from dsx.evals.case import Finding
from dsx.evals.registry import BY_ID, Bundle
from dsx.evals.world import World, build_world
from dsx.label import LABEL, REASON, OutcomeReason, compute
from dsx.measure import (
    BaselineRule,
    Prediction,
    RuleKind,
    align_scores,
    measure_against_baseline,
    measure_contrast,
    segment_bias,
    stability_across_windows,
)
from dsx.outcome import (
    ComparisonMode,
    MissingEventCause,
    MissingEventMeaning,
    OutcomeDefinition,
    PositiveClass,
)
from dsx.policy import Blocked
from dsx.project import ProjectForm
from dsx.roles import Availability, ColumnSpec, Role, Schema, TemporalKind
from dsx.runner import run
from dsx.samples import Extent, Purpose, SampleLedger, Training, _as_polars_sees
from dsx.split import SplitResult, Window, split_by_windows

# --- H1: обучение на выборке блокирует измерение на ней же ------------------


def test_h1_fitting_on_sample_blocks_measurement_on_same_sample() -> None:
    rng = np.random.default_rng(1)
    n = 200
    frame = pl.DataFrame(
        {
            LABEL: rng.integers(0, 2, size=n).astype(np.int8),
            "x": rng.normal(size=n),
        }
    )
    sl = SampleLedger()
    sl.declare_features(["x"])
    sl.register(
        "резерв",
        Extent(
            units=frozenset(str(i) for i in range(n)),
            since=dt.datetime(2024, 1, 1),
            until=dt.datetime(2024, 2, 1),
        ),
        frame=frame,
    )

    sl.checkout("резерв", Purpose.FITTING, "попытка обучиться на резерве")

    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)
    with pytest.raises(Blocked, match="P1"):
        measure_against_baseline(sl, "резерв", pl.Series(np.full(n, 0.5)), rule)
    with pytest.raises(Blocked, match="P1"):
        sl.measure("резерв")


# --- H2: обучение окна обязано проверять decision < window.start ------------


def test_h2_split_by_windows_excludes_future_decided_at_from_train() -> None:
    t_win = dt.datetime(2024, 3, 1)
    t_end = dt.datetime(2024, 4, 1)

    frame = pl.DataFrame(
        {
            "entity_id": ["past_ok", "future_decision_early_event", "eval_row"],
            "decided_at": [
                dt.datetime(2024, 1, 10),
                dt.datetime(2024, 3, 15),  # решение ПОСЛЕ начала окна!
                dt.datetime(2024, 3, 20),
            ],
            "deadline_on": [
                dt.datetime(2024, 1, 20),
                dt.datetime(2024, 2, 1),  # срок ДО начала окна
                dt.datetime(2024, 3, 25),
            ],
            "event_at": [
                dt.datetime(2024, 1, 15),
                dt.datetime(2024, 3, 16),  # событие после решения -> наблюдаемо, но срок < t_win!
                dt.datetime(2024, 3, 22),
            ],
        }
    )
    schema = Schema(
        columns=[
            ColumnSpec(name="entity_id", role=Role.ENTITY_ID),
            ColumnSpec(name="decided_at", role=Role.DECISION_TIME, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="deadline_on", role=Role.DEADLINE, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="event_at", role=Role.OUTCOME_COMPONENT, temporal=TemporalKind.INSTANT),
        ]
    )
    world = World(frames={"main": frame}, schema=schema)
    definition = OutcomeDefinition(
        event_column="event_at",
        deadline_column="deadline_on",
        comparison=ComparisonMode.DIRECT,
        positive_class=PositiveClass.EVENT_AFTER_DEADLINE,
        missing_causes=[
            MissingEventCause(
                name="не было",
                meaning=MissingEventMeaning.NOT_OCCURRED,
                assumption="запись полна",
            )
        ],
        event_name="событие",
        deadline_name="срок",
    )

    result = split_by_windows(
        world,
        definition,
        windows=[Window("w0", t_win, t_end)],
        snapshot=dt.datetime(2024, 5, 1),
    )
    train_ids = set(result.parts[0].train["entity_id"].to_list())
    assert "past_ok" in train_ids
    assert "future_decision_early_event" not in train_ids


# --- H3: конкурирующие исходы с BY_DATE и NULL event_kind -------------------


def test_h3_competing_by_date_same_day_and_null_kind_censor() -> None:
    frame = pl.DataFrame(
        {
            "entity_id": ["target_hit", "rival_same_day", "null_kind_in_time", "rival_after_day"],
            "decided_at": [dt.datetime(2024, 1, 1)] * 4,
            "deadline_on": [dt.datetime(2024, 1, 10, 0, 0)] * 4,
            "event_at": [
                dt.datetime(2024, 1, 10, 12, 0),  # тот же день -> в срок по BY_DATE
                dt.datetime(2024, 1, 10, 18, 0),  # конкурент в тот же день -> цензура!
                dt.datetime(2024, 1, 5, 12, 0),  # вид NULL в срок -> цензура!
                dt.datetime(2024, 1, 11, 1, 0),  # следующий день -> не цензура
            ],
            "event_kind": ["target", "rival", None, "rival"],
        }
    )
    schema = Schema(
        columns=[
            ColumnSpec(name="entity_id", role=Role.ENTITY_ID),
            ColumnSpec(name="decided_at", role=Role.DECISION_TIME, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="deadline_on", role=Role.DEADLINE, temporal=TemporalKind.DATE),
            ColumnSpec(name="event_at", role=Role.OUTCOME_COMPONENT, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="event_kind", role=Role.EVENT_KIND),
        ]
    )
    world = World(frames={"main": frame}, schema=schema)
    definition = OutcomeDefinition(
        event_column="event_at",
        deadline_column="deadline_on",
        comparison=ComparisonMode.BY_DATE,
        positive_class=PositiveClass.EVENT_WITHIN_DEADLINE,
        missing_causes=[
            MissingEventCause(
                name="не было",
                meaning=MissingEventMeaning.NOT_OCCURRED,
                assumption="запись полна",
            )
        ],
        event_name="событие",
        deadline_name="срок",
        primary_kind="target",
    )

    labelled = compute(world, definition, snapshot=dt.datetime(2024, 2, 1))
    by_id = {
        row["entity_id"]: (row[LABEL], row[REASON])
        for row in labelled.select("entity_id", LABEL, REASON).iter_rows(named=True)
    }
    assert by_id["target_hit"] == (1, OutcomeReason.OBSERVED.value)
    assert by_id["rival_same_day"] == (None, OutcomeReason.CENSORED.value)
    assert by_id["null_kind_in_time"] == (None, OutcomeReason.CENSORED.value)
    assert by_id["rival_after_day"] == (0, OutcomeReason.OBSERVED.value)

    # То же самое в compute_by_kind
    by_kind = {o.kind: o for o in compute_by_kind(world, definition)}
    target_rows = {
        row["entity_id"]: (row[LABEL], row[REASON])
        for row in by_kind["target"].frame.select("entity_id", LABEL, REASON).iter_rows(named=True)
    }
    assert target_rows == by_id


# --- H4: верхняя граница snapshot в compute и empirical.py ------------------


def test_h4_snapshot_masks_events_after_observed_until() -> None:
    snapshot = dt.datetime(2024, 2, 1)
    frame = pl.DataFrame(
        {
            "entity_id": ["before_snap", "after_snap_immature", "after_snap_past_deadline"],
            "decided_at": [
                dt.datetime(2024, 1, 1),
                dt.datetime(2024, 1, 20),
                dt.datetime(2024, 1, 1),
            ],
            "deadline_on": [
                dt.datetime(2024, 1, 20),
                dt.datetime(2024, 2, 15),  # срок позже snapshot -> незрелый
                dt.datetime(2024, 1, 15),  # срок раньше snapshot -> факт просрочки известен
            ],
            "event_at": [
                dt.datetime(2024, 1, 10),
                dt.datetime(2024, 2, 10),  # случилось после snapshot!
                dt.datetime(2024, 2, 10),  # случилось после snapshot, но срок уже истёк
            ],
            "x": [1.0, 2.0, 3.0],
        }
    )
    schema = Schema(
        columns=[
            ColumnSpec(name="entity_id", role=Role.ENTITY_ID),
            ColumnSpec(name="decided_at", role=Role.DECISION_TIME, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="deadline_on", role=Role.DEADLINE, temporal=TemporalKind.INSTANT),
            ColumnSpec(name="event_at", role=Role.OUTCOME_COMPONENT, temporal=TemporalKind.INSTANT),
            ColumnSpec(
                name="x",
                role=Role.FEATURE,
                availability=Availability.AT_DECISION,
                source_of_claim="тест",
                value_as_of="decided_at",
            ),
        ]
    )
    world = World(frames={"main": frame}, schema=schema)
    definition = OutcomeDefinition(
        event_column="event_at",
        deadline_column="deadline_on",
        comparison=ComparisonMode.DIRECT,
        positive_class=PositiveClass.EVENT_AFTER_DEADLINE,
        missing_causes=[
            MissingEventCause(
                name="не было",
                meaning=MissingEventMeaning.NOT_OCCURRED,
                assumption="запись полна",
            )
        ],
        event_name="событие",
        deadline_name="срок",
    )

    labelled = compute(world, definition, snapshot=snapshot)
    rows = {
        r["entity_id"]: (r[LABEL], r[REASON])
        for r in labelled.select("entity_id", LABEL, REASON).iter_rows(named=True)
    }
    assert rows["before_snap"] == (0, OutcomeReason.OBSERVED.value)
    assert rows["after_snap_immature"] == (None, OutcomeReason.IMMATURE.value)
    assert rows["after_snap_past_deadline"] == (1, OutcomeReason.OBSERVED.value)

    # empirical.py передаёт context.observed_until в compute: идеальная утечка
    # на событиях февраля видна при снимке 1 марта, но НЕ видна при снимке 1 февраля.
    from dsx.task import OutcomeTiming, TargetKind, TaskSpec

    n = 200
    is_late = np.arange(n) % 2 == 1
    leak_frame = pl.DataFrame(
        {
            "entity_id": [f"e-{i}" for i in range(n)],
            "decided_at": [dt.datetime(2024, 1, 1)] * n,
            "deadline_on": [dt.datetime(2024, 2, 15)] * n,
            "event_at": [
                dt.datetime(2024, 2, 20) if late else dt.datetime(2024, 2, 10) for late in is_late
            ],
            "x": is_late.astype(float),
        }
    )
    leak_world = World(frames={"main": leak_frame}, schema=schema)
    task = TaskSpec(target_kind=TargetKind.BINARY, outcome_timing=OutcomeTiming.DELAYED)

    late_ctx = Context(leak_world, definition, task, None, observed_until=dt.datetime(2024, 3, 1))
    early_ctx = Context(leak_world, definition, task, None, observed_until=dt.datetime(2024, 2, 1))
    assert [s.finding for s in ImplausibleSeparation().run(late_ctx)] == [
        Finding.FEATURE_AFTER_DECISION
    ]
    assert ImplausibleSeparation().run(early_ctx) == []


# --- H5: BaselineRule guard + ID-aligned scoring ----------------------------


def test_h5_baseline_rule_blocks_internal_and_undeclared_features() -> None:
    with pytest.raises(ValidationError, match="служебная колонка"):
        BaselineRule(kind=RuleKind.THRESHOLD, feature=LABEL, threshold=0.5)
    with pytest.raises(ValidationError, match="служебная колонка"):
        BaselineRule(kind=RuleKind.THRESHOLD, feature="__label_known_at", threshold=0.5)

    n = 100
    rng = np.random.default_rng(42)
    frame = pl.DataFrame(
        {
            "entity_id": [f"id-{i}" for i in range(n)],
            LABEL: rng.integers(0, 2, size=n).astype(np.int8),
            "allowed_feat": rng.normal(size=n),
            "secret_future": rng.normal(size=n),
        }
    )
    sl = SampleLedger()
    sl.set_allowed_features(["allowed_feat"])
    sl.declare_features(["allowed_feat"])
    sl.register(
        "резерв",
        Extent(
            units=frozenset(frame["entity_id"].to_list()),
            since=dt.datetime(2024, 1, 1),
            until=dt.datetime(2024, 2, 1),
        ),
        frame=frame,
    )

    bad_rule = BaselineRule(kind=RuleKind.THRESHOLD, feature="secret_future", threshold=0.0)
    with pytest.raises(ValueError, match="не входит в объявленные признаки"):
        measure_against_baseline(sl, "резерв", pl.Series(np.full(n, 0.5)), bad_rule)
    assert not sl.was_measured("резерв"), "ошибка правила не должна сжигать резерв"

    # И stability_across_windows также блокирует необъявленный признак правила
    sl_win = SampleLedger()
    sl_win.set_allowed_features(["allowed_feat"])
    sl_win.declare_features(["allowed_feat"])
    start = dt.datetime(2024, 2, 1)
    eval_units = frozenset(frame["entity_id"].to_list())
    known = dt.datetime(2024, 1, 15)
    epoch, zoned = _as_polars_sees(known)
    sl_win.register_window(
        "w0",
        start=start,
        extent=Extent(units=eval_units, since=start, until=dt.datetime(2024, 3, 1)),
        evaluation=eval_units,
        frame=frame,
        training=Training(
            frame=pl.DataFrame({LABEL: [0, 1]}),
            rows=2,
            units=frozenset({"train-0", "train-1"}),
            labels_known_until=epoch,
            labels_known_text=f"{known:%Y-%m-%d %H:%M}",
            zoned=zoned,
        ),
    )
    fit = sl_win.training("w0", "обучение")
    with pytest.raises(ValueError, match="не входит в объявленные признаки"):
        stability_across_windows(
            sl_win, {"w0": Prediction(fit=fit, scores=pl.Series(np.full(n, 0.5)))}, bad_rule
        )
    assert not sl_win.selections("w0")


def test_h5_id_aligned_scores_dataframe_reorders_and_rejects_bad_keys() -> None:
    rng = np.random.default_rng(7)
    n = 300
    signal = rng.normal(size=n)
    prob = 1 / (1 + np.exp(-signal))
    labels = (rng.random(n) < prob).astype(np.int8)
    ids = [f"u-{i}" for i in range(n)]
    frame = pl.DataFrame(
        {
            "entity_id": ids,
            LABEL: labels,
            "x": signal,
        }
    )
    perm = rng.permutation(n)
    shuffled_df = pl.DataFrame(
        {
            "entity_id": [ids[i] for i in perm],
            "score": [float(prob[i]) for i in perm],
        }
    )
    aligned = align_scores(frame, shuffled_df, on="entity_id")
    assert np.allclose(aligned.to_numpy(), prob)

    def make_ledger() -> SampleLedger:
        sl = SampleLedger()
        sl.declare_features(["x"])
        sl.register(
            "резерв",
            Extent(
                units=frozenset(ids),
                since=dt.datetime(2024, 1, 1),
                until=dt.datetime(2024, 2, 1),
            ),
            frame=frame,
        )
        return sl

    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)
    v_series = measure_against_baseline(make_ledger(), "резерв", pl.Series(prob), rule)
    v_df = measure_against_baseline(make_ledger(), "резерв", shuffled_df, rule, on="entity_id")
    assert v_df.ranking.model == pytest.approx(v_series.ranking.model)
    assert v_df.brier.model == pytest.approx(v_series.brier.model)

    # Дубликат ключа и отсутствующий ключ отвергаются ДО списания резерва
    sl = make_ledger()
    dup_df = pl.concat([shuffled_df.head(n - 1), shuffled_df.head(1)])
    with pytest.raises(ValueError, match="дубликаты"):
        measure_against_baseline(sl, "резерв", dup_df, rule, on="entity_id")
    assert not sl.was_measured("резерв")

    missing_df = shuffled_df.head(n - 1)
    with pytest.raises(ValueError, match="не совпадают"):
        measure_against_baseline(sl, "резерв", missing_df, rule, on="entity_id")
    assert not sl.was_measured("резерв")

    # И measure_contrast тоже принимает выровненные DataFrame
    c_df = measure_contrast(
        sl,
        "резерв",
        shuffled_df,
        pl.DataFrame({"entity_id": [ids[i] for i in perm], "score": [0.5] * n}),
        "модель",
        "константа",
        on="entity_id",
    )
    assert c_df.left == pytest.approx(v_series.ranking.model)
    assert sl.was_measured("резерв")


# --- M1: три краевых случая N19 (count, обвал заполненности, расширение) ----


def _n19_context_with_extra(name: str, values: pl.Series) -> Context:
    world = build_world()
    frame = world.main.with_columns(values.alias(name))
    schema = Schema(
        columns=[
            *world.schema.columns,
            ColumnSpec(
                name=name,
                role=Role.FEATURE,
                value_as_of="decided_at",
                availability=Availability.AT_DECISION,
                source_of_claim="тест",
            ),
        ]
    )
    clean_bundle = BY_ID["clean-baseline"]
    bundle = Bundle(
        case=clean_bundle.case,
        build=lambda: World(frames={**world.frames, "main": frame}, schema=schema),
        outcome=clean_bundle.outcome,
    )
    ctx = context_for(bundle)
    assert ctx.split is not None and ctx.split.reserved is not None
    one_split = SplitResult(parts=[ctx.split.parts[-1]], reserved=ctx.split.reserved)
    return Context(ctx.world, ctx.outcome, ctx.task, one_split, ctx.observed_until)


def test_m1_n19_column_named_count_does_not_crash() -> None:
    world = build_world()
    rng = np.random.default_rng(11)
    ctx = _n19_context_with_extra("count", pl.Series(rng.integers(0, 5, size=world.main.height)))
    assert FeatureShiftInReserve().run(ctx) == []


def test_m1_n19_catches_fill_rate_collapse_in_reserve() -> None:
    world = build_world()
    lo = world.main["decided_at"].min()
    reserve_from = lo + dt.timedelta(days=480)
    is_res = world.main["decided_at"] >= reserve_from
    vals = pl.when(is_res).then(None).otherwise(pl.lit(1.0))
    frame = world.main.with_columns(vals.alias("sensor_ok"))
    ctx = _n19_context_with_extra("sensor_ok", frame["sensor_ok"])

    signals = FeatureShiftInReserve().run(ctx)
    assert [s.finding for s in signals] == [Finding.FEATURE_SHIFT_IN_RESERVE]
    assert "заполненность" in signals[0].detail


def test_m1_n19_catches_range_expansion_in_reserve() -> None:
    world = build_world()
    rng = np.random.default_rng(19)
    lo = world.main["decided_at"].min()
    reserve_from = lo + dt.timedelta(days=480)
    is_res = (world.main["decided_at"] >= reserve_from).to_numpy()
    arr = rng.uniform(0.0, 1.0, size=world.main.height)
    arr[is_res] = rng.uniform(-100.0, 100.0, size=int(is_res.sum()))
    ctx = _n19_context_with_extra("wide_scale", pl.Series(arr))

    signals = FeatureShiftInReserve().run(ctx)
    assert [s.finding for s in signals] == [Finding.FEATURE_SHIFT_IN_RESERVE]
    assert "wide_scale" in signals[0].detail


# --- M2: дубликат register, окно «резерв», ошибка не сжигает резерв ---------


def test_m2_duplicate_register_and_reserved_window_name_and_unburned_reserve() -> None:
    sl = SampleLedger()
    sl.register("резерв")
    with pytest.raises(ValueError, match="уже зарегистрирована"):
        sl.register("резерв")

    payload = yaml.safe_load(BASE_PROJECT_FORM)
    payload["split"]["windows"][0]["name"] = "резерв"
    with pytest.raises(ValidationError, match="зарезервировано"):
        ProjectForm(**payload)

    # Ошибка длины или P11 в measure_against_baseline не сжигает резерв
    n = 100
    frame = pl.DataFrame({LABEL: [0, 1] * 50, "x": np.linspace(0.0, 1.0, n)})
    sl2 = SampleLedger()
    sl2.register(
        "резерв",
        Extent(
            units=frozenset(str(i) for i in range(n)),
            since=dt.datetime(2024, 1, 1),
            until=dt.datetime(2024, 2, 1),
        ),
        frame=frame,
    )
    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)

    with pytest.raises(Blocked, match="P11"):
        measure_against_baseline(sl2, "резерв", pl.Series(np.full(n, 0.5)), rule)
    assert not sl2.was_measured("резерв")

    sl2.declare_features(["x"])
    with pytest.raises(ValueError, match="не выровнены"):
        measure_against_baseline(sl2, "резерв", pl.Series([0.5, 0.5]), rule)
    assert not sl2.was_measured("резерв")

    verdict = measure_against_baseline(sl2, "резерв", pl.Series(np.full(n, 0.5)), rule)
    assert verdict.rows == n
    assert sl2.was_measured("резерв")


# --- M3: несуществующая колонка в value_as_of видна в отчёте ----------------


def test_m3_unknown_value_as_of_column_surfaces_in_unverifiable_questions() -> None:
    payload = yaml.safe_load(BASE_PROJECT_FORM)
    for col in payload["columns"]:
        if col["name"] == "lead_days":
            col["value_as_of"] = "typo_fixed"
    f = ProjectForm(**payload)
    questions = " ".join(f.unverifiable_declarations())
    assert "lead_days" in questions
    assert "typo_fixed" in questions

    result = run(f, BY_ID["clean-baseline"].build().main)
    assert "typo_fixed" in result.study.render()


# --- M4: segment_bias считает predicted и observed по одним и тем же строкам


def test_m4_segment_bias_excludes_null_and_nan_scores_from_observed_mean() -> None:
    # Первые 200 строк: label=1, score=1.0 -> идеальная калибровка (bias=0).
    # Вторые 200 строк: label=0, score=None -> если не отфильтровать, observed=0.5,
    # predicted=1.0, и segment_bias придумал бы ложное смещение +0.5!
    frame = pl.DataFrame(
        {
            LABEL: [1] * 200 + [0] * 200 + [0] * 50,
            "seg": ["A"] * 450,
        }
    )
    scores = pl.Series("s", [1.0] * 200 + [None] * 200 + [float("nan")] * 50, dtype=pl.Float64)

    segments = segment_bias(frame, scores, ["seg"], min_rows=100)
    assert len(segments) == 1
    assert segments[0].rows == 200
    assert segments[0].predicted == pytest.approx(1.0)
    assert segments[0].observed == pytest.approx(1.0)
    assert segments[0].bias == pytest.approx(0.0)


# --- P2 ревью v1.0.1: несовместимые dtype ключей и невалидный costs ---------


def test_p2_align_scores_rejects_mismatched_and_nested_key_dtypes() -> None:
    frame = pl.DataFrame({"id": pl.Series([0, 1], dtype=pl.Int64), LABEL: [0, 1]})
    bool_scores = pl.DataFrame({"id": [False, True], "score": [0.1, 0.9]})
    float_scores = pl.DataFrame({"id": [0.0, 1.0], "score": [0.1, 0.9]})

    with pytest.raises(ValueError, match="тип ключевой колонки"):
        align_scores(frame, bool_scores, on="id")
    with pytest.raises(ValueError, match="тип ключевой колонки"):
        align_scores(frame, float_scores, on="id")

    nested_frame = pl.DataFrame({"id": [[1], [2]], LABEL: [0, 1]})
    nested_scores = pl.DataFrame({"id": [[1], [2]], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="не подходит"):
        align_scores(nested_frame, nested_scores, on="id")


def test_p2_invalid_costs_does_not_burn_reserve() -> None:
    n = 100
    frame = pl.DataFrame({LABEL: [0, 1] * 50, "x": np.linspace(0.0, 1.0, n)})
    sl = SampleLedger()
    sl.declare_features(["x"])
    sl.register(
        "резерв",
        Extent(
            units=frozenset(str(i) for i in range(n)),
            since=dt.datetime(2024, 1, 1),
            until=dt.datetime(2024, 2, 1),
        ),
        frame=frame,
    )
    rule = BaselineRule(kind=RuleKind.CONSTANT, constant=0.5)

    with pytest.raises(ValueError, match="Costs"):
        measure_against_baseline(sl, "резерв", pl.Series(np.full(n, 0.5)), rule, costs="bad")  # type: ignore[arg-type]
    assert not sl.was_measured("резерв")


# --- V1: версия пакета синхронизирована с pyproject.toml --------------------


def test_v1_package_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert dsx.__version__ == declared == "1.0.1"
