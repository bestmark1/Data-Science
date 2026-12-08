"""Проба подключения контроля на синтетическом мире той же формы (DS-005).

Для любой формы (`project.yaml`) проба действует одним единым путём: валидирует
формуляр напрямую штатным `ProjectForm.model_validate` (подставляя контрольную
роль для `control['column']`), синтезирует `DataFrame` на временном диапазоне
формы, подкладывает дефект строго в данные и прогоняет настоящий
`dsx.runner.run(form, frame)` (сплит, чистку окон `purge_overlapping_train`, все
проверки `ALL_CHECKS` и регистрацию выборок). Реестр `dsx.evals.registry.ALL`
служит каталогом наличия механизма воспроизведения находки в ядре.

Ядро `src/dsx/` при этом не изменяется: модуль живёт в `protocol/` и пользуется
только публичным интерфейсом `dsx.*`.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import ValidationError

from dsx import runner
from dsx.checks import ALL_CHECKS
from dsx.evals.case import Finding
from dsx.evals.registry import ALL
from dsx.evals.world import build_world
from dsx.label import LabelError
from dsx.outcome import (
    ComparisonMode,
    MissingEventMeaning,
    OutcomeContractError,
    OutcomeDefinition,
    PositiveClass,
)
from dsx.project import ProjectForm
from dsx.roles import Availability, Role, Schema, TemporalKind
from dsx.task import (
    ObjectLifetime,
    TaskSpec,
    UnsupportedTask,
    require_supported,
)

FEATURE_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "window_lookback_days",
        "window_lag_days",
        "window_source",
        "window_clock",
        "direction",
        "measured_at",
    }
)
"""Поля `ColumnForm`, которые `ColumnSpec` запрещает вне роли `feature`.

`window_*` и `direction` запрещены напрямую (`_only_features_have_windows`,
`_only_features_have_a_direction`), `measured_at` — транзитивно через
`_measured_at_needs_a_window`. Используется и при временной подстановке
не-`feature` роли контроля в пробе, и в `_form_identity` при снятии контроля.
"""

# Известные пояснения к строкам проверок, чтобы отказ называл первопричину в ядре.
KNOWN_SILENCE_NOTES: dict[Finding, tuple[str, str]] = {
    Finding.VALUE_REVISED_AFTER_DECISION: (
        "value_as_of",
        "проверка S10 пропускает случай, когда объявленный момент фиксации равен "
        "моменту решения: `checks/premise_check.py` — «if fixed == decision.name: continue»",
    ),
}

# Находки, зависящие от декларации схемы/исхода/сплита (не требуют переписывания схемы).
_DECLARATIVE_FINDINGS = frozenset(
    {
        Finding.UNDECLARED_TEMPORAL_KIND,
        Finding.MIXED_TEMPORAL_COMPARISON,
        Finding.OUTCOME_COMPONENT_AS_FEATURE,
        Finding.UNDECLARED_AVAILABILITY,
        Finding.UNDECLARED_FEATURE_WINDOW,
        Finding.WINDOWS_OVERLAP,
        Finding.COMPETING_KINDS_COLLAPSED,
        Finding.SIMULTANEITY_UNDECLARED,
    }
)


# Колоночные находки: при заданном `control['column']` сигнал обязан относиться именно к ней.
_COLUMN_SCOPED_FINDINGS = frozenset(
    {
        Finding.UNDECLARED_TEMPORAL_KIND,
        Finding.OUTCOME_COMPONENT_AS_FEATURE,
        Finding.FEATURE_AFTER_DECISION,
        Finding.UNDECLARED_AVAILABILITY,
        Finding.SENTINEL_AS_VALUE,
        Finding.POST_TREATMENT_MISSINGNESS,
        Finding.UNDECLARED_FEATURE_WINDOW,
        Finding.FEATURE_WINDOW_OVERLAP,
        Finding.FEATURE_WINDOW_MISMATCH,
        Finding.WINDOW_CLOCK_UNKNOWABLE,
        Finding.VALUE_REVISED_AFTER_DECISION,
        Finding.DIRECTION_CONTRADICTS_DOMAIN,
        Finding.UNSTABLE_FEATURE_RELATION,
        Finding.INCOMPARABLE_SUPPORT,
        Finding.FEATURE_SHIFT_IN_RESERVE,
        Finding.UNDECLARED_GROUP,
        Finding.INFORMATIVE_UNOBSERVABILITY,
        Finding.UNDECLARED_COLUMN,
        Finding.PREMISE_MISMATCH,
    }
)


def _tmp_col(frame: pl.DataFrame, prefix: str = "__dsx_probe_tmp__") -> str:
    """Вернуть уникальное служебное имя колонки, гарантированно отсутствующее в `frame`."""
    name = prefix
    idx = 0
    existing = set(frame.columns)
    while name in existing:
        idx += 1
        name = f"{prefix}{idx}"
    return name


def _extract_bracket_list(detail: str, bracket_start: int) -> list[str] | None:
    """Извлечь Python-список строк `[...]` с учётом кавычек и скобок внутри имён колонок."""
    quote: str | None = None
    escaped = False
    depth = 0
    for idx in range(bracket_start, len(detail)):
        ch = detail[idx]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    parsed = ast.literal_eval(detail[bracket_start : idx + 1])
                except (SyntaxError, ValueError):
                    return None
                if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                    return parsed
                return None
    return None


def _bracket_contains(detail: str, prefixes: tuple[str, ...], col_name: str) -> bool:
    if not detail.startswith(prefixes):
        return False
    bracket_start = detail.find("[")
    if bracket_start == -1:
        return False
    items = _extract_bracket_list(detail, bracket_start)
    return items is not None and col_name in items


def _signal_matches_column(
    expected: Finding,
    ctrl_col: str,
    detail: str,
    *,
    schema: Schema | None = None,
) -> bool:
    """Проверить по точной грамматике сигнала, что он относится именно к `ctrl_col`."""
    quoted = f"{ctrl_col!r}"
    spec = schema.get(ctrl_col) if schema is not None else None

    if expected in (
        Finding.UNDECLARED_TEMPORAL_KIND,
        Finding.OUTCOME_COMPONENT_AS_FEATURE,
        Finding.SENTINEL_AS_VALUE,
    ):
        return detail.startswith(f"колонка {quoted} ")
    if expected in (
        Finding.FEATURE_AFTER_DECISION,
        Finding.DIRECTION_CONTRADICTS_DOMAIN,
        Finding.INCOMPARABLE_SUPPORT,
        Finding.FEATURE_SHIFT_IN_RESERVE,
    ):
        return detail.startswith(f"признак {quoted} ")
    if expected is Finding.UNDECLARED_AVAILABILITY:
        return detail.startswith(f"доступность признака {quoted} ")
    if expected is Finding.POST_TREATMENT_MISSINGNESS:
        return detail.startswith(f"пропуск признака {quoted} ")
    if expected is Finding.UNDECLARED_FEATURE_WINDOW:
        return _bracket_contains(detail, ("признаки [",), ctrl_col)
    if expected is Finding.FEATURE_WINDOW_OVERLAP:
        if spec is not None and spec.role is Role.ENTITY_ID:
            return True
        return f"шире всех у {quoted})" in detail
    if expected is Finding.FEATURE_WINDOW_MISMATCH:
        if spec is not None and spec.role is Role.MEASURED_AT and schema is not None:
            return any(
                detail.startswith(f"{c.name}: у ")
                for c in schema.by_role(Role.FEATURE)
                if c.measured_at == ctrl_col
            )
        return detail.startswith(f"{ctrl_col}: у ")
    if expected is Finding.WINDOW_CLOCK_UNKNOWABLE:
        is_windowed_feature = (
            spec is not None and spec.role is Role.FEATURE and spec.window is not None
        )
        if is_windowed_feature:
            return detail.startswith(f"окно признака {quoted} ") or _bracket_contains(
                detail, ("признаки [",), ctrl_col
            )
        return (
            detail.startswith(f"окно признака {quoted} ")
            or f" отсчитывается по {quoted}, а запись становится известной в " in detail
            or f", а запись становится известной в {quoted}: " in detail
            or _bracket_contains(detail, ("признаки [",), ctrl_col)
        )
    if expected is Finding.VALUE_REVISED_AFTER_DECISION:
        is_s10_subject = spec is not None and spec.role in (Role.DEADLINE, Role.FEATURE)
        if is_s10_subject:
            return detail.startswith(f"значение {quoted} ") or _bracket_contains(
                detail, ("срок [", "признаки ["), ctrl_col
            )
        return (
            detail.startswith(f"значение {quoted} ")
            or f" зафиксировано на момент {quoted}, а решение принималось в " in detail
            or _bracket_contains(detail, ("срок [", "признаки ["), ctrl_col)
        )
    if expected is Finding.UNSTABLE_FEATURE_RELATION:
        return detail.startswith(f"признак {quoted} ") or detail.startswith(
            f"сила связи признака {quoted} "
        )
    if expected is Finding.UNDECLARED_GROUP:
        open_idx = detail.find("(")
        close_idx = detail.rfind(")")
        if open_idx == -1 or close_idx <= open_idx:
            return False
        return f"{quoted}:" in detail[open_idx + 1 : close_idx]
    if expected is Finding.INFORMATIVE_UNOBSERVABILITY:
        return detail.startswith(f"наблюдаемость исхода связана с признаком {quoted} ")
    if expected is Finding.UNDECLARED_COLUMN:
        return _bracket_contains(detail, ("колонки [",), ctrl_col)
    if expected is Finding.PREMISE_MISMATCH:
        if spec is None:
            return False
        if spec.role is Role.STATUS:
            return detail.startswith("process:")
        if spec.role is Role.DECISION_TIME:
            return detail.startswith("stream:")
        return False
    return quoted in detail or detail.startswith(f"{ctrl_col}:")


def _entity_overlap_key(schema: Schema, task: TaskSpec) -> str | None:
    """Ключ, который N2 (`EntityOverlapAcrossSplits`) фактически проверяет в ядре."""
    if task.object_lifetime is ObjectLifetime.RECURRING:
        keys = schema.by_role(Role.ENTITY_ID)
    else:
        keys = schema.by_role(Role.NATURAL_KEY) or schema.by_role(Role.ENTITY_ID)
    return keys[0].name if keys else None


def _status_toggle_pair(outcome: OutcomeDefinition) -> tuple[str | None, str | None] | None:
    """Пара `(не-not_occurred, not_occurred)` для переключения наблюдаемости через `status`."""
    status_map = outcome.status_meaning()
    fallback = outcome.fallback_meaning()
    not_occ_explicit = next(
        (v for v, m in status_map.items() if m is MissingEventMeaning.NOT_OCCURRED),
        None,
    )
    other_explicit = next(
        (v for v, m in status_map.items() if m is not MissingEventMeaning.NOT_OCCURRED),
        None,
    )
    if not_occ_explicit is not None:
        if other_explicit is not None:
            return other_explicit, not_occ_explicit
        if fallback is not MissingEventMeaning.NOT_OCCURRED:
            return None, not_occ_explicit
    if fallback is MissingEventMeaning.NOT_OCCURRED and other_explicit is not None:
        return other_explicit, None
    return None


def _future_deadline(observed_until: dt.datetime) -> dt.datetime | None:
    """Подобрать момент позже `observed_until` без переполнения на краевых датах (9999-12-31)."""
    obs_ref = (
        observed_until.astimezone(dt.UTC)
        if observed_until.tzinfo is not None
        else observed_until
    )
    for delta in (dt.timedelta(days=180), dt.timedelta(days=1), dt.timedelta(seconds=1)):
        try:
            return obs_ref + delta
        except OverflowError:
            continue
    return None


def _column_participates_in_finding(
    expected: Finding,
    ctrl_col: str,
    schema: Schema,
    outcome: OutcomeDefinition,
    task: TaskSpec,
) -> bool:
    """Участвует ли колонка `ctrl_col` (с её ролью) в проверках, порождающих `expected`."""
    spec = schema.get(ctrl_col)
    if spec is None:
        return False
    decision_col = schema.decision_time.name if schema.decision_time else None
    ev_col = outcome.event_column
    dl_col = outcome.deadline_column

    def _first_role_name(role: Role) -> str | None:
        cols = schema.by_role(role)
        return cols[0].name if cols else None

    if expected is Finding.UNDECLARED_COLUMN:
        return False
    if expected in (Finding.EVENT_BEFORE_DECISION, Finding.OUTCOME_KNOWN_AT_DECISION):
        return ctrl_col in (ev_col, decision_col)
    if expected is Finding.MIXED_TEMPORAL_COMPARISON:
        return ctrl_col in (ev_col, dl_col)
    if expected is Finding.STATUS_TIMESTAMP_CONFLICT:
        return ctrl_col == _first_role_name(Role.STATUS) or ctrl_col == ev_col
    if expected is Finding.SURROGATE_KEY_AS_ENTITY:
        return ctrl_col == _first_role_name(Role.ENTITY_ID) or spec.role is Role.NATURAL_KEY
    if expected is Finding.ENTITY_OVERLAP_ACROSS_SPLITS:
        return ctrl_col == _entity_overlap_key(schema, task)
    if expected is Finding.GROUP_OVERLAP_ACROSS_SPLITS:
        return ctrl_col == _first_role_name(Role.GROUP_ID)
    if expected in (Finding.TRUNCATED_TAIL, Finding.MISSING_PERIOD):
        return spec.role is Role.DECISION_TIME
    if expected is Finding.LABEL_IMMATURITY:
        if ctrl_col in (decision_col, dl_col, ev_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        return False
    if expected is Finding.OBSERVABILITY_VARIES_OVER_TIME:
        return ctrl_col in (decision_col, ev_col, dl_col)
    if expected is Finding.OBSERVATION_REASON_MATTERS:
        if ctrl_col == _first_role_name(Role.OBSERVATION_REASON) or ctrl_col in (ev_col, dl_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        if ctrl_col == _first_role_name(Role.EVENT_KIND):
            return outcome.primary_kind is not None
        return False
    if expected is Finding.NON_STATIONARY_TARGET:
        if ctrl_col in (decision_col, ev_col, dl_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        if ctrl_col == _first_role_name(Role.EVENT_KIND):
            return outcome.primary_kind is not None
        return False
    if expected is Finding.DEGENERATE_OUTCOME:
        if outcome.degenerate_beyond is None:
            return False
        if ctrl_col in (decision_col, ev_col, dl_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        if ctrl_col == _first_role_name(Role.EVENT_KIND):
            return outcome.primary_kind is not None
        return False
    if expected is Finding.RATE_CONTRADICTS_EXPECTATION:
        if ctrl_col in (decision_col, ev_col, dl_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        if ctrl_col == _first_role_name(Role.EVENT_KIND):
            return outcome.primary_kind is not None
        return False
    if expected is Finding.PREMISE_MISMATCH:
        return ctrl_col == _first_role_name(Role.STATUS) or spec.role is Role.DECISION_TIME
    if expected in (Finding.COMPETING_KINDS_COLLAPSED, Finding.SIMULTANEITY_UNDECLARED):
        return ctrl_col == _first_role_name(Role.EVENT_KIND)
    if expected is Finding.WINDOWS_OVERLAP:
        return False
    if expected is Finding.NO_RESERVED_MEASUREMENT_SAMPLE:
        return spec.role is Role.DECISION_TIME
    if expected in (Finding.UNUSABLE_TRAINING_PART, Finding.UNUSABLE_MEASURED_PART):
        if ctrl_col in (decision_col, ev_col, dl_col):
            return True
        if ctrl_col == _first_role_name(Role.STATUS):
            return _status_toggle_pair(outcome) is not None
        if ctrl_col == _first_role_name(Role.EVENT_KIND):
            return outcome.primary_kind is not None
        return False
    if expected is Finding.DUPLICATE_ROWS:
        return False
    if expected is Finding.FEATURE_WINDOW_OVERLAP:
        return spec.role in (Role.FEATURE, Role.ENTITY_ID)
    if expected is Finding.FEATURE_WINDOW_MISMATCH:
        if spec.role is Role.FEATURE:
            return spec.measured_at is not None and spec.window is not None
        if spec.role is Role.MEASURED_AT:
            return any(
                c.measured_at == ctrl_col and c.window is not None
                for c in schema.by_role(Role.FEATURE)
            )
        return False
    return True


def validate_project_form(form: dict[str, Any]) -> str | None:
    """Проверить фактический `project.yaml` штатным `ProjectForm.model_validate`."""
    if not isinstance(form, dict):
        return "формуляр проекта должен быть отображением `project.yaml`"
    try:
        pf = ProjectForm.model_validate(form)
        pf.schema_spec()
        require_supported(pf.task.to_spec())
    except (ValidationError, UnsupportedTask, ValueError) as exc:
        return str(exc)
    return None


def _build_project_form(
    form: dict[str, Any], control: dict[str, Any]
) -> tuple[ProjectForm | None, str | None]:
    """Собрать и провалидировать `ProjectForm` штатным `ProjectForm.model_validate`."""
    if not isinstance(form, dict):
        return None, "формуляр проекта должен быть отображением `project.yaml`"
    raw_columns = form.get("columns")
    if not isinstance(raw_columns, list) or not raw_columns:
        return None, "в формуляре отсутствует список `columns`"

    ctrl_col = control.get("column")
    ctrl_role_raw = control.get("role")

    patched_columns: list[Any] = []
    found_ctrl = False
    for item in raw_columns:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None, "некорректная запись колонки в `columns`"
        payload = dict(item)
        if ctrl_col and payload["name"] == ctrl_col:
            found_ctrl = True
            if ctrl_role_raw is not None:
                try:
                    new_role = Role(ctrl_role_raw)
                except ValueError:
                    return None, f"недопустимая роль контроля {ctrl_role_raw!r} для {ctrl_col!r}"
                payload["role"] = new_role.value
                if new_role is not Role.FEATURE:
                    if "availability" not in item:
                        payload["availability"] = Availability.UNKNOWN.value
                    for field in FEATURE_ONLY_FIELDS:
                        payload.pop(field, None)
        patched_columns.append(payload)

    if ctrl_col and not found_ctrl:
        return None, f"колонка {ctrl_col!r} отсутствует в формуляре"

    patched_form = dict(form)
    patched_form["columns"] = patched_columns
    try:
        pf = ProjectForm.model_validate(patched_form)
        pf.schema_spec()
        require_supported(pf.task.to_spec())
        return pf, None
    except (ValidationError, UnsupportedTask, ValueError) as exc:
        return None, str(exc)


def _status_values(outcome: OutcomeDefinition) -> tuple[str | None, str]:
    """Выбрать пару статусов из `missing_causes` (только `not_occurred` для базовых строк)."""
    dist = [c for c in outcome.missing_causes if c.status_value]
    not_occurred = [c for c in dist if c.meaning is MissingEventMeaning.NOT_OCCURRED]
    if not not_occurred:
        fallback = dist[0].status_value if dist else "aborted"
        assert fallback is not None
        return None, fallback
    primary = not_occurred[0].status_value
    fallback_other = "completed" if primary == "aborted" else "aborted"
    other = next((c.status_value for c in dist if c.status_value != primary), fallback_other)
    assert other is not None
    return primary, other


def _densify_sparse_windows(
    base: pl.DataFrame,
    pf: ProjectForm,
    expected: Finding,
    rng: np.random.Generator,
    *,
    min_rows_per_window: int = 260,
) -> pl.DataFrame:
    """Досыпать строки в короткие оценочные окна, не меняя период и ключи."""
    if expected in (
        Finding.UNUSABLE_MEASURED_PART,
        Finding.UNUSABLE_TRAINING_PART,
        Finding.NO_RESERVED_MEASUREMENT_SAMPLE,
        Finding.MISSING_PERIOD,
        Finding.TRUNCATED_TAIL,
    ):
        return base
    lo = base["decided_at"].min()
    if not isinstance(lo, dt.datetime):
        return base

    extras: list[pl.DataFrame] = []
    for w_idx, w in enumerate(pf.split.windows):
        w_start = lo + dt.timedelta(days=w.start_day)
        w_stop = lo + dt.timedelta(days=w.stop_day)
        if w_stop <= w_start:
            continue
        in_win = base.filter(
            (pl.col("decided_at") >= w_start) & (pl.col("decided_at") < w_stop)
        ).height
        if in_win >= min_rows_per_window:
            continue
        need = min_rows_per_window - in_win
        pick_idx = rng.integers(0, base.height, size=need).tolist()
        sample = base[pick_idx]
        span_sec = max((w_stop - w_start).total_seconds(), 1.0)
        offsets = [
            w_start + dt.timedelta(seconds=float(sec))
            for sec in rng.uniform(0.0, max(span_sec - 1.0, 0.0), size=need)
        ]
        new_dec = pl.Series("__new_dec", offsets, dtype=base["decided_at"].dtype)
        shifted = (
            sample.with_columns(new_dec)
            .with_columns(
                pl.col("__new_dec").alias("decided_at"),
                (pl.col("deadline_on") + (pl.col("__new_dec") - pl.col("decided_at"))).alias(
                    "deadline_on"
                ),
                (pl.col("event_at") + (pl.col("__new_dec") - pl.col("decided_at"))).alias(
                    "event_at"
                ),
                pl.Series(
                    "entity_id", [f"e_win_{w_idx}_{k:05d}" for k in range(need)]
                ),
            )
            .drop("__new_dec")
        )
        extras.append(shifted)

    if not extras:
        return base
    return pl.concat([base, *extras])


def _synthesize_frame(
    pf: ProjectForm,
    schema: Schema,
    outcome: OutcomeDefinition,
    task: TaskSpec,
    expected: Finding,
    ctrl_col: str | None,
) -> pl.DataFrame:
    """Синтезировать `DataFrame` ровно под схему, сплит и `observed_until` формы `ProjectForm`."""
    rng = np.random.default_rng(19)
    day_bounds = [w.stop_day for w in pf.split.windows] + [pf.split.reserve_from_day]
    if pf.split.reserve_until_day is not None:
        day_bounds.append(pf.split.reserve_until_day)
    max_day = max(day_bounds)
    total_days = max(max_day + 60, 540)
    rows = min(max(4000, int(math.ceil(total_days * 7.5))), 35_000)

    raw = build_world(rows=rows, days=total_days, seed=7).main
    raw_hi = raw["decided_at"].max()
    assert isinstance(raw_hi, dt.datetime)
    is_tz_aware = pf.observed_until.tzinfo is not None
    obs_naive = (
        pf.observed_until.astimezone(dt.UTC).replace(tzinfo=None)
        if is_tz_aware
        else pf.observed_until
    )
    # Завершаем данные за 60 дней до `pf.observed_until`, чтобы нормальные события созрели.
    shift = (obs_naive - dt.timedelta(days=60)) - raw_hi
    shifted_raw = raw.with_columns(
        (pl.col("decided_at") + shift).alias("decided_at"),
        (pl.col("deadline_on") + shift).alias("deadline_on"),
        (pl.col("event_at") + shift).alias("event_at"),
    )
    status_cols_pre = schema.by_role(Role.STATUS)
    first_status_pre = status_cols_pre[0].name if status_cols_pre else None
    event_kind_cols_pre = schema.by_role(Role.EVENT_KIND)
    first_event_kind_pre = event_kind_cols_pre[0].name if event_kind_cols_pre else None
    decision_pre = schema.decision_time.name if schema.decision_time else None
    min_win_rows = 260
    if (
        expected is Finding.RATE_CONTRADICTS_EXPECTATION
        and outcome.expected_positive_rate is not None
        and ctrl_col is not None
        and ctrl_col in (first_status_pre, first_event_kind_pre, decision_pre)
    ):
        r_exp = outcome.expected_positive_rate
        within_exp = outcome.expected_within or 0.0
        after_exp = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
        if ctrl_col == first_event_kind_pre and outcome.primary_kind is not None:
            can_censor_hit = (1.0 - r_exp) > within_exp if after_exp else r_exp > within_exp
            if can_censor_hit:
                surv = max(r_exp if after_exp else (1.0 - r_exp), 0.04)
                min_win_rows = min(max(260, math.ceil(135.0 / surv)), 3500)
            else:
                margin = (r_exp - within_exp) if after_exp else ((1.0 - r_exp) - within_exp)
                p_rare = min(0.10, max(0.02, margin * 0.5))
                surv_base = p_rare / max(r_exp if after_exp else (1.0 - r_exp), 0.05)
                min_win_rows = min(max(260, math.ceil(135.0 / max(surv_base, 0.04))), 3500)
        elif ctrl_col == first_status_pre:
            min_win_rows = 420
        elif ctrl_col == decision_pre:
            # После переноса одного класса в окне должна остаться >= 100 строк второго класса.
            surv_dec = (
                (1.0 - r_exp)
                if r_exp > within_exp
                else r_exp
            )
            min_win_rows = min(max(300, math.ceil(140.0 / max(surv_dec, 0.05))), 3500)
    elif (
        expected is Finding.DEGENERATE_OUTCOME
        and ctrl_col is not None
        and ctrl_col == decision_pre
    ):
        min_win_rows = 300

    base = _densify_sparse_windows(
        shifted_raw, pf, expected, rng, min_rows_per_window=min_win_rows
    )
    dl_col_spec = schema.get(outcome.deadline_column)
    use_naive_with_date_dl = (
        is_tz_aware
        and outcome.comparison is ComparisonMode.BY_DATE
        and dl_col_spec is not None
        and dl_col_spec.temporal is TemporalKind.DATE
    )
    if is_tz_aware and not use_naive_with_date_dl:
        base = base.with_columns(
            pl.col("decided_at").dt.replace_time_zone("UTC").alias("decided_at"),
            pl.col("deadline_on").dt.replace_time_zone("UTC").alias("deadline_on"),
            pl.col("event_at").dt.replace_time_zone("UTC").alias("event_at"),
        )
    n = base.height

    decided = base["decided_at"]
    deadline_raw = base["deadline_on"]
    event_raw = base["event_at"]
    primary_status, _ = _status_values(outcome)

    # Имена колонок, на которые ссылаются как на время (`value_as_of`, `measured_at`, `clock`).
    time_refs: set[str] = set()
    for col in schema.columns:
        if col.value_as_of:
            time_refs.add(col.value_as_of)
        if col.measured_at:
            time_refs.add(col.measured_at)
        if col.window and col.window.clock:
            time_refs.add(col.window.clock)

    status_cols = schema.by_role(Role.STATUS)
    first_status = status_cols[0].name if status_cols else None
    event_kind_cols = schema.by_role(Role.EVENT_KIND)
    first_event_kind = event_kind_cols[0].name if event_kind_cols else None
    decision_name = schema.decision_time.name if schema.decision_time else None
    status_pair = _status_toggle_pair(outcome)
    prep_status_immaturity = (
        expected is Finding.LABEL_IMMATURITY
        and ctrl_col is not None
        and ctrl_col == first_status
        and status_pair is not None
    )
    prep_status_unusable = (
        expected in (Finding.UNUSABLE_TRAINING_PART, Finding.UNUSABLE_MEASURED_PART)
        and ctrl_col is not None
        and ctrl_col == first_status
        and status_pair is not None
    )
    prep_status_conflict = (
        expected is Finding.STATUS_TIMESTAMP_CONFLICT
        and ctrl_col is not None
        and ctrl_col == first_status
    )
    prep_ev_immaturity = (
        expected is Finding.LABEL_IMMATURITY
        and ctrl_col is not None
        and ctrl_col == outcome.event_column
    )
    prep_dl_immaturity = (
        expected is Finding.LABEL_IMMATURITY
        and ctrl_col is not None
        and ctrl_col == outcome.deadline_column
    )
    prep_dec_immaturity = (
        expected is Finding.LABEL_IMMATURITY
        and ctrl_col is not None
        and ctrl_col == decision_name
    )
    prep_dl_obs_time = (
        expected is Finding.OBSERVABILITY_VARIES_OVER_TIME
        and ctrl_col is not None
        and ctrl_col == outcome.deadline_column
    )
    prep_dec_obs_time = (
        expected is Finding.OBSERVABILITY_VARIES_OVER_TIME
        and ctrl_col is not None
        and ctrl_col == decision_name
    )
    prep_dec_nonstat = (
        expected is Finding.NON_STATIONARY_TARGET
        and ctrl_col is not None
        and ctrl_col == decision_name
    )
    prep_reason_balanced = (
        expected is Finding.OBSERVATION_REASON_MATTERS
        and ctrl_col is not None
        and schema.get(ctrl_col) is not None
        and schema.get(ctrl_col).role is Role.OBSERVATION_REASON
    )
    prep_post_treatment = (
        expected is Finding.POST_TREATMENT_MISSINGNESS
        and ctrl_col is not None
        and first_status is not None
    )
    prep_inf_unobs_ctrl = (
        expected is Finding.INFORMATIVE_UNOBSERVABILITY and ctrl_col is not None
    )
    prep_surrogate_entity = (
        expected is Finding.SURROGATE_KEY_AS_ENTITY
        and ctrl_col is not None
        and schema.get(ctrl_col) is not None
        and schema.get(ctrl_col).role is Role.ENTITY_ID
    )
    prep_surrogate_nk = (
        expected is Finding.SURROGATE_KEY_AS_ENTITY
        and ctrl_col is not None
        and schema.get(ctrl_col) is not None
        and schema.get(ctrl_col).role is Role.NATURAL_KEY
    )
    prep_status_rate = (
        expected in (Finding.DEGENERATE_OUTCOME, Finding.RATE_CONTRADICTS_EXPECTATION)
        and ctrl_col is not None
        and ctrl_col == first_status
        and status_pair is not None
    )
    prep_status_nonstat = (
        expected is Finding.NON_STATIONARY_TARGET
        and ctrl_col is not None
        and ctrl_col == first_status
        and status_pair is not None
    )
    prep_status_reason = (
        expected is Finding.OBSERVATION_REASON_MATTERS
        and ctrl_col is not None
        and ctrl_col == first_status
        and status_pair is not None
    )
    prep_kind_balanced = (
        expected
        in (
            Finding.DEGENERATE_OUTCOME,
            Finding.RATE_CONTRADICTS_EXPECTATION,
            Finding.NON_STATIONARY_TARGET,
            Finding.OBSERVATION_REASON_MATTERS,
        )
        and ctrl_col is not None
        and ctrl_col == first_event_kind
        and outcome.primary_kind is not None
    )
    prep_kind_unusable = (
        expected in (Finding.UNUSABLE_TRAINING_PART, Finding.UNUSABLE_MEASURED_PART)
        and ctrl_col is not None
        and ctrl_col == first_event_kind
        and outcome.primary_kind is not None
    )
    prep_rate_or_degen_cols = (
        expected in (Finding.RATE_CONTRADICTS_EXPECTATION, Finding.DEGENERATE_OUTCOME)
        and ctrl_col is not None
        and ctrl_col in (decision_name, outcome.event_column, outcome.deadline_column)
    )
    first_start_day = min((w.start_day for w in pf.split.windows), default=999)
    prep_fast_overlap = (
        expected
        in (Finding.ENTITY_OVERLAP_ACROSS_SPLITS, Finding.GROUP_OVERLAP_ACROSS_SPLITS)
        and ctrl_col is not None
        and first_start_day < 45
    )

    needs_future = (
        prep_status_immaturity
        or prep_ev_immaturity
        or prep_dec_immaturity
        or prep_dl_obs_time
        or prep_inf_unobs_ctrl
    )
    future_dl = _future_deadline(pf.observed_until) if needs_future else None
    immature_mask = (
        pl.Series([i % 3 == 0 for i in range(n)])
        if (
            prep_status_immaturity
            or prep_ev_immaturity
            or prep_dl_immaturity
            or prep_inf_unobs_ctrl
        )
        else None
    )
    dec_lo = decided.min()
    dec_hi = decided.max()
    dec_mid = (
        dec_lo + (dec_hi - dec_lo) // 2
        if isinstance(dec_lo, dt.datetime) and isinstance(dec_hi, dt.datetime)
        else None
    )
    win_mid = (
        _window_midpoint(pl.DataFrame({"__d": decided}), "__d", pf)
        if prep_status_nonstat
        else None
    )
    first_win_cut = (
        dec_lo + dt.timedelta(days=min(w.start_day for w in pf.split.windows))
        if isinstance(dec_lo, dt.datetime) and pf.split.windows
        else None
    )
    _, other_status = _status_values(outcome)
    valid_missing_status = next(iter(outcome.status_meaning()), None)
    distinct_present_status = (
        "__dsx_present_status__"
        if valid_missing_status != "__dsx_present_status__"
        else "__dsx_present_status_alt__"
    )

    data: dict[str, pl.Series] = {}
    numeric_idx = 0
    for col in schema.columns:
        name = col.name
        if col.role is Role.DECISION_TIME:
            data[name] = decided.alias(name)
        elif name == outcome.deadline_column:
            if col.temporal is TemporalKind.INSTANT:
                dl_series = (deadline_raw + dt.timedelta(hours=12)).alias(name)
            elif use_naive_with_date_dl:
                dl_series = deadline_raw.dt.date().alias(name)
            else:
                dl_series = deadline_raw.alias(name)
            if (
                (prep_status_immaturity or prep_ev_immaturity or prep_inf_unobs_ctrl)
                and immature_mask is not None
                and future_dl is not None
            ):
                dl_series = (
                    pl.DataFrame({name: dl_series})
                    .select(
                        pl.when(immature_mask)
                        .then(pl.lit(future_dl).cast(dl_series.dtype))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_dec_immaturity and first_win_cut is not None and future_dl is not None:
                dl_series = (
                    pl.DataFrame({name: dl_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") < first_win_cut)
                        .then(pl.lit(future_dl).cast(dl_series.dtype))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_dl_obs_time and dec_mid is not None and future_dl is not None:
                dl_series = (
                    pl.DataFrame({name: dl_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") >= dec_mid)
                        .then(pl.lit(future_dl).cast(dl_series.dtype))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_fast_overlap and first_win_cut is not None:
                fast_dl = (
                    pl.col("__d").dt.truncate("1d")
                    if col.temporal is TemporalKind.DATE
                    else pl.col("__d") + dt.timedelta(minutes=5)
                )
                dl_series = (
                    pl.DataFrame({name: dl_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") < first_win_cut)
                        .then(fast_dl.cast(dl_series.dtype))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            data[name] = dl_series
        elif name == outcome.event_column:
            if col.temporal is TemporalKind.DATE:
                ev_series = event_raw.dt.truncate("1d").alias(name)
            else:
                ev_series = event_raw.alias(name)
            if (
                prep_status_immaturity or prep_dl_immaturity or prep_inf_unobs_ctrl
            ) and immature_mask is not None:
                ev_series = (
                    pl.DataFrame({name: ev_series})
                    .select(pl.when(immature_mask).then(None).otherwise(pl.col(name)).alias(name))
                    .to_series()
                )
            elif prep_dec_immaturity and first_win_cut is not None:
                ev_series = (
                    pl.DataFrame({name: ev_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") < first_win_cut)
                        .then(None)
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_status_unusable:
                ev_series = pl.Series(name, [None] * n, dtype=ev_series.dtype)
            elif prep_status_rate:
                after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                if (
                    expected is Finding.RATE_CONTRADICTS_EXPECTATION
                    and outcome.expected_positive_rate is not None
                ):
                    r_exp = outcome.expected_positive_rate
                    within_exp = outcome.expected_within or 0.0
                    # Исключение `ev=None` переходом `not_occ -> non_not_occ` двигает долю к 0%
                    # (для `after`) или к 100% (для `within`); если этот край уже внутри допуска,
                    # начинаем с `non_not_occ` и включаем `ev=None` переходом в `not_occ`.
                    drop_hits = (r_exp > within_exp) if after else ((1.0 - r_exp) > within_exp)
                    pos_ev = (
                        pl.col("__dl") + dt.timedelta(days=5)
                        if after
                        else pl.col("__dl") - dt.timedelta(days=1)
                    )
                    neg_ev = (
                        pl.col("__dl") - dt.timedelta(days=1)
                        if after
                        else pl.col("__dl") + dt.timedelta(days=5)
                    )
                    if drop_hits:
                        null_frac = r_exp if after else (1.0 - r_exp)
                        thr = max(1, min(999, int(round(null_frac * 1000))))
                        null_mask = pl.Series([((i * 997) % 1000) < thr for i in range(n)])
                        # На непустых строках — противоположный класс (доля `base` == r_exp).
                        other_ev = neg_ev if after else pos_ev
                        ev_series = (
                            pl.DataFrame({"__dl": deadline_raw})
                            .select(
                                pl.when(null_mask)
                                .then(None)
                                .otherwise(other_ev.cast(ev_series.dtype))
                                .alias(name)
                            )
                            .to_series()
                        )
                    else:
                        # 65% `ev=None` (исключены на `base`), 35% размечены ровно с долей `r_exp`.
                        non_null_mask = pl.Series([((i * 997) % 1000) < 350 for i in range(n)])
                        pos_thr = max(1, min(349, int(round(350 * r_exp))))
                        pos_mask = pl.Series([((i * 997) % 1000) < pos_thr for i in range(n)])
                        ev_series = (
                            pl.DataFrame({"__dl": deadline_raw})
                            .select(
                                pl.when(~non_null_mask)
                                .then(None)
                                .when(pos_mask)
                                .then(pos_ev.cast(ev_series.dtype))
                                .otherwise(neg_ev.cast(ev_series.dtype))
                                .alias(name)
                            )
                            .to_series()
                        )
                else:
                    even_mask = pl.Series([i % 2 == 0 for i in range(n)])
                    ev_series = (
                        pl.DataFrame({"__dl": deadline_raw})
                        .select(
                            pl.when(even_mask)
                            .then(None)
                            .otherwise(
                                (pl.col("__dl") - dt.timedelta(days=1)).cast(ev_series.dtype)
                            )
                            .alias(name)
                        )
                        .to_series()
                    )
            elif prep_status_nonstat and win_mid is not None:
                even_mask = pl.Series([i % 2 == 0 for i in range(n)])
                ev_series = (
                    pl.DataFrame({"__d": decided, "__dl": deadline_raw})
                    .select(
                        pl.when((pl.col("__d") >= win_mid) & even_mask)
                        .then(None)
                        .otherwise((pl.col("__dl") - dt.timedelta(days=1)).cast(ev_series.dtype))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_status_reason:
                # У `reason_a` (`i % 2 == 0`) половина без события, у `reason_b` — событие до срока.
                null_a = pl.Series([(i % 2 == 0) and ((i // 2) % 2 == 0) for i in range(n)])
                ev_series = (
                    pl.DataFrame({"__dl": deadline_raw})
                    .select(
                        pl.when(null_a)
                        .then(None)
                        .otherwise((pl.col("__dl") - dt.timedelta(days=1)).cast(ev_series.dtype))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_status_conflict:
                odd_mask = pl.Series([i % 2 == 1 for i in range(n)])
                ev_series = (
                    pl.DataFrame({name: ev_series})
                    .select(pl.when(odd_mask).then(None).otherwise(pl.col(name)).alias(name))
                    .to_series()
                )
            elif prep_dl_obs_time and dec_mid is not None:
                ev_series = (
                    pl.DataFrame({name: ev_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") >= dec_mid)
                        .then(None)
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_dec_obs_time:
                odd_mask = pl.Series([i % 2 == 1 for i in range(n)])
                ev_series = (
                    pl.DataFrame({name: ev_series})
                    .select(pl.when(odd_mask).then(None).otherwise(pl.col(name)).alias(name))
                    .to_series()
                )
            elif prep_rate_or_degen_cols:
                # Выравниваем базовую долю под ожидание (или 50% для N15), чтобы `base` молчал.
                after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                if (
                    expected is Finding.RATE_CONTRADICTS_EXPECTATION
                    and outcome.expected_positive_rate is not None
                ):
                    r_exp = outcome.expected_positive_rate
                    p_after = r_exp if after else (1.0 - r_exp)
                else:
                    p_after = 0.5
                thr = max(1, min(999, int(round(p_after * 1000))))
                pos_mask = pl.Series([((i * 997) % 1000) < thr for i in range(n)])
                ev_series = (
                    pl.DataFrame({"__dl": deadline_raw})
                    .select(
                        pl.when(pos_mask)
                        .then((pl.col("__dl") + dt.timedelta(days=5)).cast(ev_series.dtype))
                        .otherwise((pl.col("__dl") - dt.timedelta(days=2)).cast(ev_series.dtype))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_dec_nonstat or prep_reason_balanced or prep_kind_balanced:
                if (
                    prep_kind_balanced
                    and expected is Finding.RATE_CONTRADICTS_EXPECTATION
                    and outcome.expected_positive_rate is not None
                ):
                    r_exp = outcome.expected_positive_rate
                    within_exp = outcome.expected_within or 0.0
                    after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                    can_censor_hit = (1.0 - r_exp) > within_exp if after else r_exp > within_exp
                    if can_censor_hit:
                        # На `base` доля ровно `r_exp` (0 N13); цензура `ev <= dl` даёт 100%/0%.
                        p_after = r_exp if after else (1.0 - r_exp)
                    else:
                        margin = (r_exp - within_exp) if after else ((1.0 - r_exp) - within_exp)
                        p_after = min(0.10, max(0.02, margin * 0.5))
                    thr = max(1, min(999, int(round(p_after * 1000))))
                    even_mask = pl.Series([((i * 997) % 1000) < thr for i in range(n)])
                else:
                    # Период 8 ортогонален `observation_reason` и `event_kind`.
                    even_mask = pl.Series([(i // 4) % 2 == 0 for i in range(n)])
                ev_series = (
                    pl.DataFrame({"__dl": deadline_raw})
                    .select(
                        pl.when(even_mask)
                        .then((pl.col("__dl") + dt.timedelta(days=5)).cast(ev_series.dtype))
                        .otherwise((pl.col("__dl") - dt.timedelta(days=2)).cast(ev_series.dtype))
                        .alias(name)
                    )
                    .to_series()
                )
            elif prep_kind_unusable:
                ev_series = (
                    pl.DataFrame({"__dl": deadline_raw})
                    .select(
                        (pl.col("__dl") - dt.timedelta(days=1)).cast(ev_series.dtype).alias(name)
                    )
                    .to_series()
                )
            elif prep_fast_overlap and first_win_cut is not None:
                fast_ev = (
                    pl.col("__d").dt.truncate("1d")
                    if col.temporal is TemporalKind.DATE
                    else pl.col("__d") + dt.timedelta(minutes=1)
                )
                ev_series = (
                    pl.DataFrame({name: ev_series, "__d": decided})
                    .select(
                        pl.when(pl.col("__d") < first_win_cut)
                        .then(fast_ev.cast(ev_series.dtype))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                    .to_series()
                )
            data[name] = ev_series
        elif col.role is Role.ENTITY_ID:
            if expected is Finding.ENTITY_OVERLAP_ACROSS_SPLITS:
                data[name] = pl.Series(name, [f"e_{i:06d}" for i in range(n)])
            elif prep_surrogate_entity:
                data[name] = pl.Series(name, [f"obj_{i % 200:04d}" for i in range(n)])
            elif prep_surrogate_nk:
                data[name] = pl.Series(name, [f"row_{i:06d}" for i in range(n)])
            elif task.object_lifetime is ObjectLifetime.RECURRING:
                data[name] = pl.Series(name, [f"e{i % 200:04d}" for i in range(n)])
            else:
                data[name] = base["entity_id"].alias(name)
        elif col.role is Role.NATURAL_KEY:
            if expected is Finding.ENTITY_OVERLAP_ACROSS_SPLITS:
                data[name] = pl.Series(name, [f"obj_{i:06d}" for i in range(n)])
            elif prep_surrogate_nk:
                data[name] = pl.Series(name, [f"nk_{i:06d}" for i in range(n)])
            else:
                data[name] = pl.Series(name, [f"obj_{i % 200:04d}" for i in range(n)])
        elif col.role is Role.GROUP_ID:
            if expected is Finding.GROUP_OVERLAP_ACROSS_SPLITS:
                data[name] = pl.Series(name, [f"grp_{i:06d}" for i in range(n)])
            else:
                data[name] = pl.Series(name, [f"grp_{i % 80:03d}" for i in range(n)])
        elif col.role is Role.STATUS:
            if prep_status_immaturity and name == first_status and status_pair is not None:
                non_not_occ, not_occ = status_pair
                vals_st = [non_not_occ if i % 3 == 0 else not_occ for i in range(n)]
                data[name] = pl.Series(name, vals_st, dtype=pl.String)
            elif prep_status_unusable and name == first_status and status_pair is not None:
                _, not_occ = status_pair
                data[name] = pl.Series(name, [not_occ] * n, dtype=pl.String)
            elif prep_status_rate and name == first_status and status_pair is not None:
                non_not_occ, not_occ = status_pair
                base_st = not_occ
                if (
                    expected is Finding.RATE_CONTRADICTS_EXPECTATION
                    and outcome.expected_positive_rate is not None
                ):
                    r_exp = outcome.expected_positive_rate
                    within_exp = outcome.expected_within or 0.0
                    after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                    drop_hits = (r_exp > within_exp) if after else ((1.0 - r_exp) > within_exp)
                    base_st = not_occ if drop_hits else non_not_occ
                data[name] = pl.Series(name, [base_st] * n, dtype=pl.String)
            elif (
                (prep_status_nonstat or prep_status_reason)
                and name == first_status
                and status_pair is not None
            ):
                non_not_occ, _ = status_pair
                data[name] = pl.Series(name, [non_not_occ] * n, dtype=pl.String)
            elif prep_status_conflict and name == first_status:
                vals_cf = [
                    valid_missing_status if i % 2 == 1 else distinct_present_status
                    for i in range(n)
                ]
                data[name] = pl.Series(name, vals_cf, dtype=pl.String)
            elif prep_post_treatment and name == first_status:
                late_arr = (event_raw.dt.date() > deadline_raw.dt.date()).fill_null(False).to_list()
                vals_pt = [other_status if is_late else primary_status for is_late in late_arr]
                data[name] = pl.Series(name, vals_pt, dtype=pl.String)
            else:
                data[name] = pl.Series(name, [primary_status] * n, dtype=pl.String)
        elif col.role is Role.EVENT_KIND:
            primary_kind = outcome.primary_kind or "kind_a"
            sim_val = task.simultaneous_kind_value
            if (
                expected is Finding.SIMULTANEITY_UNDECLARED
                and sim_val
                and sim_val != primary_kind
                and task.simultaneous_kinds is not None
                and task.simultaneous_kinds.value == "not_possible"
            ):
                other_kind = sim_val
            else:
                forbidden = {primary_kind, sim_val}
                other_kind = next(
                    k for k in ("kind_other", "kind_alt", "kind_second") if k not in forbidden
                )
            if (
                prep_kind_balanced
                or prep_kind_unusable
                or prep_status_rate
                or prep_rate_or_degen_cols
            ) and name == first_event_kind:
                if (
                    prep_kind_balanced
                    and expected is Finding.RATE_CONTRADICTS_EXPECTATION
                    and outcome.expected_positive_rate is not None
                ):
                    r_exp = outcome.expected_positive_rate
                    within_exp = outcome.expected_within or 0.0
                    after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                    can_censor_hit = (1.0 - r_exp) > within_exp if after else r_exp > within_exp
                    if not can_censor_hit:
                        # Часть `ev <= dl` не цензурируем на `base`, чтобы доля == r_exp.
                        p_target = r_exp if after else (1.0 - r_exp)
                        margin = (r_exp - within_exp) if after else ((1.0 - r_exp) - within_exp)
                        p_after = min(0.10, max(0.02, margin * 0.5))
                        thr = max(1, min(999, int(round(p_after * 1000))))
                        keep_neg = p_after * (1.0 - p_target) / max(p_target, 1e-6)
                        keep_thr = min(999, thr + int(round(keep_neg * 1000)))
                        kinds = [
                            primary_kind if ((i * 997) % 1000) < keep_thr else other_kind
                            for i in range(n)
                        ]
                    else:
                        kinds = [primary_kind] * n
                else:
                    kinds = [primary_kind] * n
            else:
                # Период 4 ортогонален `observation_reason` (`i % 2`).
                kinds = [primary_kind if (i // 2) % 2 == 0 else other_kind for i in range(n)]
            data[name] = pl.Series(name, kinds)
        elif col.role is Role.OBSERVATION_REASON:
            reasons = ["reason_a" if i % 2 == 0 else "reason_b" for i in range(n)]
            data[name] = pl.Series(name, reasons)
        elif col.role in (Role.AVAILABLE_AT, Role.MEASURED_AT):
            data[name] = decided.alias(name)
        elif name in time_refs or col.temporal is not None:
            data[name] = decided.alias(name)
        else:
            # Обычные признаки / ignored: назначаем реалистичные числовые или строковые серии.
            is_target = ctrl_col == name
            if is_target and expected is Finding.INFORMATIVE_UNOBSERVABILITY:
                data[name] = pl.Series(
                    name, ["grp_a" if i % 2 == 0 else "grp_b" for i in range(n)]
                )
            elif is_target and expected in (
                Finding.SENTINEL_AS_VALUE,
                Finding.UNDECLARED_GROUP,
            ):
                data[name] = base["region"].alias(name)
            elif is_target and expected in (
                Finding.UNSTABLE_FEATURE_RELATION,
                Finding.DIRECTION_CONTRADICTS_DOMAIN,
                Finding.FEATURE_AFTER_DECISION,
                Finding.INCOMPARABLE_SUPPORT,
                Finding.FEATURE_SHIFT_IN_RESERVE,
                Finding.POST_TREATMENT_MISSINGNESS,
            ):
                data[name] = base["lead_days"].cast(pl.Float64).alias(name)
            elif numeric_idx % 3 == 0:
                data[name] = base["lead_days"].cast(pl.Float64).alias(name)
            elif numeric_idx % 3 == 1:
                data[name] = base["size"].cast(pl.Float64).alias(name)
            else:
                data[name] = pl.Series(name, np.round(rng.normal(50.0, 10.0, n), 2))
            numeric_idx += 1

    return pl.DataFrame(data)


def _window_midpoint(
    frame: pl.DataFrame, decision_col: str, pf: ProjectForm
) -> dt.datetime | None:
    """Выбрать границу разрыва между окнами (учитывая окна с одинаковым `start_day`)."""
    lo, hi = frame[decision_col].min(), frame[decision_col].max()
    if not isinstance(lo, dt.datetime) or not isinstance(hi, dt.datetime):
        return None
    windows = pf.split.windows
    distinct_starts = sorted({w.start_day for w in windows})
    if len(distinct_starts) >= 2:
        return lo + dt.timedelta(days=distinct_starts[1])
    if len(windows) >= 2:
        distinct_stops = sorted({w.stop_day for w in windows})
        if len(distinct_stops) >= 2:
            return lo + dt.timedelta(days=distinct_stops[0])
    span = max((hi - lo).days, 4)
    return lo + dt.timedelta(days=int(span * 0.65))


def _inject_data_defect(
    frame: pl.DataFrame,
    pf: ProjectForm,
    schema: Schema,
    outcome: OutcomeDefinition,
    task: TaskSpec,
    expected: Finding,
    ctrl_col: str | None,
) -> list[tuple[pl.DataFrame, dt.datetime | None]]:
    """Подложить дефект строго в данные (не меняя `schema`), вернуть `(frame, snapshot)`."""
    if expected in _DECLARATIVE_FINDINGS:
        return [(frame, None)]

    decision_col = schema.decision_time.name if schema.decision_time else None
    ev_col = outcome.event_column if outcome.event_column in frame.columns else None
    dl_col = outcome.deadline_column if outcome.deadline_column in frame.columns else None
    structural_cols = {c for c in (decision_col, ev_col, dl_col) if c is not None}
    ctrl_spec = schema.get(ctrl_col) if ctrl_col else None
    status_col = (
        ctrl_col
        if ctrl_col and ctrl_spec is not None and ctrl_spec.role is Role.STATUS
        else next((c.name for c in schema.columns if c.role is Role.STATUS), None)
    )
    entity_col = next((c.name for c in schema.columns if c.role is Role.ENTITY_ID), None)
    group_col = (
        ctrl_col
        if ctrl_col and ctrl_spec is not None and ctrl_spec.role is Role.GROUP_ID
        else next((c.name for c in schema.columns if c.role is Role.GROUP_ID), None)
    )
    event_kind_col = next((c.name for c in schema.columns if c.role is Role.EVENT_KIND), None)
    primary_kind = outcome.primary_kind
    forbidden_kinds = {primary_kind, task.simultaneous_kind_value}
    other_kind = next(
        k for k in ("kind_other", "kind_alt", "kind_second") if k not in forbidden_kinds
    )
    primary_status, other_status = _status_values(outcome)
    n = frame.height
    rng = np.random.default_rng(41)

    if expected is Finding.FEATURE_AFTER_DECISION:
        # Всегда пробуем исходный кадр (ловит декларативное `availability: after` даже на datetime),
        # а эмпирическую утечку вводим в неструктурные признаки (включая `temporal: date/instant`).
        candidates: list[tuple[pl.DataFrame, dt.datetime | None]] = [(frame, None)]
        raw_targets = (
            [ctrl_col]
            if ctrl_col
            else [c.name for c in schema.usable_features()]
        )
        injectable = [
            t
            for t in raw_targets
            if t in frame.columns
            and t not in structural_cols
            and (schema.get(t) is not None and schema.get(t).role is Role.FEATURE)
        ]
        if injectable and ev_col and dl_col:
            late = (pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()).fill_null(False)
            leak = (pl.col(ev_col).dt.date() - pl.col(dl_col).dt.date()).dt.total_days()
            exprs: list[pl.Expr] = []
            for t in injectable:
                dtype = frame[t].dtype
                if dtype in (pl.Date, pl.Datetime) or isinstance(dtype, pl.Datetime):
                    base_d1 = frame[t].min()
                    if isinstance(base_d1, (dt.datetime, dt.date)):
                        base_d2 = base_d1 + dt.timedelta(days=1)
                        exprs.append(
                            pl.when(late)
                            .then(pl.lit(base_d1).cast(dtype))
                            .otherwise(pl.lit(base_d2).cast(dtype))
                            .alias(t)
                        )
                else:
                    exprs.append(leak.cast(pl.Float64).alias(t))
            if exprs:
                candidates.append((frame.with_columns(exprs), None))
        return candidates

    if expected is Finding.VALUE_REVISED_AFTER_DECISION:
        if decision_col is None:
            return [(frame, None)]
        if ctrl_col:
            if ctrl_spec is not None and ctrl_spec.role in (Role.DEADLINE, Role.FEATURE):
                cols = [ctrl_spec]
            else:
                cols = [c for c in schema.columns if c.value_as_of == ctrl_col]
        else:
            cols = list(schema.columns)
        updated = frame
        for col in cols:
            if col and col.value_as_of and col.value_as_of != decision_col:
                if col.value_as_of in updated.columns:
                    later = (pl.col(decision_col) + dt.timedelta(days=15)).cast(
                        updated[col.value_as_of].dtype
                    )
                    updated = updated.with_columns(later.alias(col.value_as_of))
        return [(updated, None)]

    if expected is Finding.SENTINEL_AS_VALUE:
        # A14 проверяет любую строковую колонку схемы, кроме ссылок реально проверяемых
        # проверок `premise_check.py` (S10: deadlines + usable_features, S7: window+measured_at,
        # S9: usable_features с lookback_days > 0).
        usable_names = {c.name for c in schema.usable_features()}
        has_window_clock = any(
            c.window and c.window.clock and c.name in usable_names and c.window.lookback_days > 0.0
            for c in schema.columns
        )
        protected_roles: tuple[Role, ...] = (Role.DECISION_TIME,)
        time_refs: set[str] = set()
        for c in schema.columns:
            if c.value_as_of and (c.role is Role.DEADLINE or c.name in usable_names):
                time_refs.add(c.value_as_of)
            if c.measured_at and c.role is Role.FEATURE and c.window is not None:
                time_refs.add(c.measured_at)
            if (
                c.window
                and c.window.clock
                and c.name in usable_names
                and c.window.lookback_days > 0.0
            ):
                time_refs.add(c.window.clock)
        if has_window_clock:
            avail_cols = schema.by_role(Role.AVAILABLE_AT)
            meas_cols = schema.by_role(Role.MEASURED_AT)
            knowable = (
                avail_cols[0].name
                if avail_cols
                else (meas_cols[0].name if meas_cols else None)
            )
            if knowable:
                time_refs.add(knowable)
        targets = (
            [ctrl_col]
            if ctrl_col
            else [
                c.name
                for c in schema.columns
                if c.name not in structural_cols
                and c.name not in time_refs
                and c.role not in protected_roles
            ]
        )
        updated = frame
        tmp = _tmp_col(updated)
        picked = pl.Series(tmp, rng.random(n) < 0.35)
        for target in targets:
            spec = schema.get(target)
            if (
                spec is None
                or target not in updated.columns
                or target in structural_cols
                or target in time_refs
                or spec.role in protected_roles
            ):
                continue
            updated = (
                updated.with_columns(picked)
                .with_columns(
                    pl.when(pl.col(tmp))
                    .then(pl.lit("NA"))
                    .otherwise(pl.col(target).cast(pl.Utf8))
                    .alias(target)
                )
                .drop(tmp)
            )
        return [(updated, None)]

    if expected is Finding.POST_TREATMENT_MISSINGNESS:
        targets = (
            [ctrl_col]
            if ctrl_col
            else [c.name for c in schema.by_role(Role.FEATURE)]
        )
        if status_col and ev_col and dl_col:
            late = (pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()).fill_null(False)
            struck = late & pl.Series(rng.random(n) < 0.75)
            updated = frame
            applied = False
            for target in targets:
                if target == status_col or target not in updated.columns:
                    continue
                spec = schema.get(target)
                if spec is None or spec.role is not Role.FEATURE:
                    continue
                updated = updated.with_columns(
                    pl.when(struck).then(None).otherwise(pl.col(target)).alias(target),
                )
                applied = True
            if applied and ctrl_col is None:
                updated = updated.with_columns(
                    pl.when(struck)
                    .then(pl.lit(other_status))
                    .otherwise(pl.col(status_col))
                    .alias(status_col)
                )
            return [(updated, None)]
        return [(frame, None)]

    if expected is Finding.STATUS_TIMESTAMP_CONFLICT:
        if status_col and ev_col:
            if ctrl_col and ctrl_col == status_col:
                valid_missing = next(iter(outcome.status_meaning()), None)
                st_expr = pl.lit(valid_missing, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            mask = pl.Series(rng.random(n) < 0.3)
            f2 = frame.with_columns(
                pl.when(mask).then(None).otherwise(pl.col(ev_col)).alias(ev_col),
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.DUPLICATE_ROWS:
        return [(pl.concat([frame, frame.head(200)]), None)]

    if expected is Finding.SURROGATE_KEY_AS_ENTITY:
        if entity_col:
            nk_col = (
                ctrl_col
                if ctrl_col and ctrl_spec is not None and ctrl_spec.role is Role.NATURAL_KEY
                else next((c.name for c in schema.columns if c.role is Role.NATURAL_KEY), None)
            )
            if ctrl_col and ctrl_col == entity_col:
                sur_series = pl.Series(entity_col, [f"row_{i:06d}" for i in range(n)])
                return [(frame.with_columns(sur_series), None)]
            if ctrl_col and nk_col and ctrl_col == nk_col:
                nk_series = pl.Series(nk_col, [f"nk_{i % 200:04d}" for i in range(n)])
                return [(frame.with_columns(nk_series), None)]
            f2 = frame.with_columns(pl.Series(entity_col, [f"row_{i:06d}" for i in range(n)]))
            if nk_col:
                f2 = f2.with_columns(pl.Series(nk_col, [f"nk_{i % 200:04d}" for i in range(n)]))
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.ENTITY_OVERLAP_ACROSS_SPLITS:
        overlap_key = _entity_overlap_key(schema, task)
        if overlap_key and overlap_key in frame.columns:
            repeated = pl.Series(overlap_key, [f"e_{i % 150:04d}" for i in range(n)])
            f2 = frame.with_columns(repeated)
            cands = [(f2, None)]
            if decision_col and ev_col and dl_col:
                lo = f2[decision_col].min()
                first_start = min(w.start_day for w in pf.split.windows)
                if isinstance(lo, dt.datetime) and first_start < 45:
                    if ctrl_col is not None:
                        f_fast = frame.with_columns(
                            pl.Series(overlap_key, [f"e_{i % 5:04d}" for i in range(n)])
                        )
                        cands.append((f_fast, None))
                        return cands
                    # Для ранних окон (например `[1, 2)`) досрочно созреваем дооконные строки.
                    cut = lo + dt.timedelta(days=first_start)
                    ev_spec = schema.get(ev_col)
                    dl_spec = schema.get(dl_col)
                    fast_ev = (
                        pl.col(decision_col).dt.truncate("1d")
                        if ev_spec and ev_spec.temporal is TemporalKind.DATE
                        else pl.col(decision_col) + dt.timedelta(minutes=1)
                    )
                    fast_dl = (
                        pl.col(decision_col).dt.truncate("1d")
                        if dl_spec and dl_spec.temporal is TemporalKind.DATE
                        else pl.col(decision_col) + dt.timedelta(minutes=5)
                    )
                    f_fast = f2.with_columns(
                        pl.when(pl.col(decision_col) < cut)
                        .then(fast_ev)
                        .otherwise(pl.col(ev_col))
                        .alias(ev_col),
                        pl.when(pl.col(decision_col) < cut)
                        .then(fast_dl)
                        .otherwise(pl.col(dl_col))
                        .alias(dl_col),
                        pl.Series(overlap_key, [f"e_{i % 5:04d}" for i in range(n)]),
                    )
                    cands.append((f_fast, None))
            return cands
        return [(frame, None)]

    if expected is Finding.GROUP_OVERLAP_ACROSS_SPLITS:
        if group_col:
            repeated = pl.Series(group_col, [f"g_{i % 40:03d}" for i in range(n)])
            f2 = frame.with_columns(repeated)
            cands_g = [(f2, None)]
            if decision_col and ev_col and dl_col:
                lo = f2[decision_col].min()
                first_start = min(w.start_day for w in pf.split.windows)
                if isinstance(lo, dt.datetime) and first_start < 45:
                    if ctrl_col is not None:
                        f_fast = frame.with_columns(
                            pl.Series(group_col, [f"g_{i % 5:03d}" for i in range(n)])
                        )
                        cands_g.append((f_fast, None))
                        return cands_g
                    cut = lo + dt.timedelta(days=first_start)
                    ev_spec = schema.get(ev_col)
                    dl_spec = schema.get(dl_col)
                    fast_ev = (
                        pl.col(decision_col).dt.truncate("1d")
                        if ev_spec and ev_spec.temporal is TemporalKind.DATE
                        else pl.col(decision_col) + dt.timedelta(minutes=1)
                    )
                    fast_dl = (
                        pl.col(decision_col).dt.truncate("1d")
                        if dl_spec and dl_spec.temporal is TemporalKind.DATE
                        else pl.col(decision_col) + dt.timedelta(minutes=5)
                    )
                    f_fast = f2.with_columns(
                        pl.when(pl.col(decision_col) < cut)
                        .then(fast_ev)
                        .otherwise(pl.col(ev_col))
                        .alias(ev_col),
                        pl.when(pl.col(decision_col) < cut)
                        .then(fast_dl)
                        .otherwise(pl.col(dl_col))
                        .alias(dl_col),
                        pl.Series(group_col, [f"g_{i % 5:03d}" for i in range(n)]),
                    )
                    cands_g.append((f_fast, None))
            return cands_g
        return [(frame, None)]

    if expected is Finding.UNDECLARED_GROUP:
        if ctrl_col:
            target = (
                ctrl_col
                if ctrl_col in frame.columns
                and ctrl_col not in structural_cols
                and frame[ctrl_col].dtype not in (pl.Datetime, pl.Date)
                else None
            )
        else:
            candidates_ug = [
                c.name
                for c in (
                    list(schema.by_role(Role.IGNORED))
                    + list(schema.usable_features())
                    + list(schema.by_role(Role.FEATURE))
                    + [
                        c
                        for c in schema.columns
                        if c.role
                        not in (
                            Role.ENTITY_ID,
                            Role.NATURAL_KEY,
                            Role.GROUP_ID,
                            Role.DECISION_TIME,
                            Role.AVAILABLE_AT,
                            Role.MEASURED_AT,
                        )
                    ]
                )
                if c.name in frame.columns
                and c.name not in structural_cols
                and frame[c.name].dtype not in (pl.Datetime, pl.Date)
            ]
            target = candidates_ug[0] if candidates_ug else None
        if target and ev_col and dl_col:
            target_spec = schema.get(target)
            if (
                target_spec is not None
                and target_spec.role is Role.EVENT_KIND
                and outcome.primary_kind
            ):
                primary_kind = outcome.primary_kind
                sim_val = task.simultaneous_kind_value
                groups = [
                    primary_kind
                    if i % 60 == 0
                    else (
                        f"kind_{i % 60:02d}"
                        if f"kind_{i % 60:02d}" not in (primary_kind, sim_val)
                        else f"kind_alt_{i % 60:02d}"
                    )
                    for i in range(n)
                ]
            else:
                groups = [f"chain_{i % 60:02d}" for i in range(n)]
            return [(frame.with_columns(pl.Series(target, groups)), None)]
        return [(frame, None)]

    if expected is Finding.EVENT_BEFORE_DECISION:
        if ev_col and decision_col:
            mask = pl.Series(rng.random(n) < 0.2)
            if ctrl_col and ctrl_col == decision_col:
                f2 = frame.with_columns(
                    pl.when(mask)
                    .then((pl.col(ev_col) + dt.timedelta(days=5)).cast(frame[decision_col].dtype))
                    .otherwise(pl.col(decision_col))
                    .alias(decision_col)
                )
                return [(f2, None)]
            f2 = frame.with_columns(
                pl.when(mask)
                .then(pl.col(decision_col) - dt.timedelta(days=5))
                .otherwise(pl.col(ev_col))
                .alias(ev_col)
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.OUTCOME_KNOWN_AT_DECISION:
        if ev_col and decision_col:
            mask = pl.Series(rng.random(n) < 0.5)
            if ctrl_col and ctrl_col == decision_col:
                f2 = frame.with_columns(
                    pl.when(mask)
                    .then(pl.col(ev_col).cast(frame[decision_col].dtype))
                    .otherwise(pl.col(decision_col))
                    .alias(decision_col)
                )
                return [(f2, None)]
            f2 = frame.with_columns(
                pl.when(mask).then(pl.col(decision_col)).otherwise(pl.col(ev_col)).alias(ev_col)
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.TRUNCATED_TAIL:
        if decision_col:
            lo, hi = frame[decision_col].min(), frame[decision_col].max()
            if isinstance(lo, dt.datetime) and isinstance(hi, dt.datetime):
                cutoff = hi - dt.timedelta(days=14)
                shift_ts = lo + dt.timedelta(days=1)
                move_mask = (
                    (pl.col(decision_col) >= cutoff)
                    & (pl.col(decision_col) < hi)
                    & pl.Series(rng.random(n) >= 0.12)
                )
                f2 = frame.with_columns(
                    pl.when(move_mask)
                    .then(pl.lit(shift_ts).cast(frame[decision_col].dtype))
                    .otherwise(pl.col(decision_col))
                    .alias(decision_col)
                )
                return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.MISSING_PERIOD:
        if decision_col:
            lo = frame[decision_col].min()
            if isinstance(lo, dt.datetime):
                a, b = lo + dt.timedelta(days=120), lo + dt.timedelta(days=175)
                shift_ts = lo + dt.timedelta(days=1)
                in_gap = (pl.col(decision_col) >= a) & (pl.col(decision_col) < b)
                f2 = frame.with_columns(
                    pl.when(in_gap)
                    .then(pl.lit(shift_ts).cast(frame[decision_col].dtype))
                    .otherwise(pl.col(decision_col))
                    .alias(decision_col)
                )
                return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.LABEL_IMMATURITY:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                _, not_occ = pair
                f2 = frame.with_columns(pl.lit(not_occ, dtype=pl.String).alias(status_col))
                return [(f2, None)]
            return [(frame, None)]
        if ctrl_col and ctrl_col == ev_col and ev_col:
            immature_mask = pl.Series([i % 3 == 0 for i in range(n)])
            f2 = frame.with_columns(
                pl.when(immature_mask).then(None).otherwise(pl.col(ev_col)).alias(ev_col)
            )
            return [(f2, None)]
        if ctrl_col and ctrl_col == dl_col and dl_col:
            future_dl = _future_deadline(pf.observed_until)
            if future_dl is None:
                return [(frame, None)]
            immature_mask = pl.Series([i % 3 == 0 for i in range(n)])
            f2 = frame.with_columns(
                pl.when(immature_mask)
                .then(pl.lit(future_dl).cast(frame[dl_col].dtype))
                .otherwise(pl.col(dl_col))
                .alias(dl_col)
            )
            return [(f2, None)]
        if ctrl_col and ctrl_col == decision_col and decision_col and pf.split.windows:
            lo = frame[decision_col].min()
            if isinstance(lo, dt.datetime):
                first_win = min(pf.split.windows, key=lambda w: w.start_day)
                cut = lo + dt.timedelta(days=first_win.start_day)
                in_win_ts = cut + dt.timedelta(hours=12)
                f2 = frame.with_columns(
                    pl.when((pl.col(decision_col) < cut) & (pl.col(decision_col) > lo))
                    .then(pl.lit(in_win_ts).cast(frame[decision_col].dtype))
                    .otherwise(pl.col(decision_col))
                    .alias(decision_col)
                )
                return [(f2, None)]
            return [(frame, None)]
        if decision_col and dl_col and ev_col:
            future_dl = _future_deadline(pf.observed_until)
            if future_dl is None:
                return [(frame, None)]
            f2 = frame.with_columns(
                pl.lit(future_dl).cast(frame[dl_col].dtype).alias(dl_col),
                pl.lit(None, dtype=frame[ev_col].dtype).alias(ev_col),
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.INFORMATIVE_UNOBSERVABILITY:
        if ctrl_col:
            target = (
                ctrl_col
                if ctrl_col in frame.columns and ctrl_col not in structural_cols
                else None
            )
        else:
            candidates_iu = [
                c.name
                for c in (list(schema.usable_features()) + list(schema.by_role(Role.FEATURE)))
                if c.name in frame.columns and c.name not in structural_cols
            ]
            target = candidates_iu[0] if candidates_iu else None
        future_dl = _future_deadline(pf.observed_until)
        if future_dl is None:
            return [(frame, None)]
        if target and dl_col and ev_col and decision_col:
            dtype = frame[target].dtype
            silent_mask = pl.Series([i % 3 == 0 for i in range(n)])
            if dtype in (pl.Date, pl.Datetime) or isinstance(dtype, pl.Datetime):
                base_d1 = frame[target].min()
                if isinstance(base_d1, (dt.datetime, dt.date)):
                    base_d2 = base_d1 + dt.timedelta(days=1)
                    target_expr: pl.Expr | pl.Series = (
                        pl.when(silent_mask)
                        .then(pl.lit(base_d1).cast(dtype))
                        .otherwise(pl.lit(base_d2).cast(dtype))
                        .alias(target)
                    )
                else:
                    target_expr = pl.col(target)
            else:
                vals = ["grp_silent" if i % 3 == 0 else "grp_seen" for i in range(n)]
                target_expr = pl.Series(target, vals)
            if ctrl_col is not None:
                # Фон ненаблюдаемости (`dl_col`, `ev_col`) уже в `base`; мутируем строго `target`.
                return [(frame.with_columns(target_expr), None)]
            f2 = frame.with_columns(
                target_expr,
                pl.when(silent_mask)
                .then(pl.lit(future_dl).cast(frame[dl_col].dtype))
                .otherwise(pl.col(dl_col))
                .alias(dl_col),
                pl.when(silent_mask)
                .then(None)
                .otherwise(pl.col(ev_col))
                .alias(ev_col),
            )
            return [(f2, None)]
        if ctrl_col is None and dl_col and ev_col and decision_col:
            # Без признаков N16 всё равно порождает сигнал цены ненаблюдаемости при доле >= 5%.
            silent_mask = pl.Series([i % 3 == 0 for i in range(n)])
            f2 = frame.with_columns(
                pl.when(silent_mask)
                .then(pl.lit(future_dl).cast(frame[dl_col].dtype))
                .otherwise(pl.col(dl_col))
                .alias(dl_col),
                pl.when(silent_mask)
                .then(None)
                .otherwise(pl.col(ev_col))
                .alias(ev_col),
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.OBSERVABILITY_VARIES_OVER_TIME:
        if decision_col and ev_col:
            lo, hi = frame[decision_col].min(), frame[decision_col].max()
            if isinstance(lo, dt.datetime) and isinstance(hi, dt.datetime):
                mid = lo + (hi - lo) // 2
                if ctrl_col and ctrl_col == dl_col and dl_col:
                    # Вторая половина с `ev_col=None` и `dl_col>horizon`; тянем срок в зрелую зону.
                    mature_dl = (pl.col(decision_col) + dt.timedelta(days=5)).cast(
                        frame[dl_col].dtype
                    )
                    f2 = frame.with_columns(
                        pl.when(pl.col(decision_col) >= mid)
                        .then(mature_dl)
                        .otherwise(pl.col(dl_col))
                        .alias(dl_col),
                    )
                    return [(f2, None)]
                if ctrl_col and ctrl_col == decision_col:
                    # Непустые события переносим в раннюю часть, пустые — в последний месяц.
                    early_ts = lo + dt.timedelta(days=15)
                    late_ts = hi - dt.timedelta(days=5)
                    f2 = frame.with_columns(
                        pl.when(pl.col(ev_col).is_null())
                        .then(pl.lit(late_ts).cast(frame[decision_col].dtype))
                        .when(pl.col(decision_col) >= hi - dt.timedelta(days=35))
                        .then(pl.lit(early_ts).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col),
                    )
                    return [(f2, None)]
                f2 = frame.with_columns(
                    pl.when(pl.col(decision_col) >= mid)
                    .then(None)
                    .otherwise(pl.col(ev_col))
                    .alias(ev_col),
                )
                return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.OBSERVATION_REASON_MATTERS:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                _, not_occ = pair
                st_expr = pl.lit(not_occ, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        reason_col = (
            ctrl_col
            if ctrl_col and ctrl_spec is not None and ctrl_spec.role is Role.OBSERVATION_REASON
            else next(
                (c.name for c in schema.columns if c.role is Role.OBSERVATION_REASON), None
            )
        )
        if (
            ctrl_col
            and ctrl_col == event_kind_col
            and event_kind_col
            and primary_kind is not None
            and reason_col
            and ev_col
            and dl_col
        ):
            censor_a = (pl.col(reason_col) == "reason_a") & (pl.col(ev_col) <= pl.col(dl_col))
            k_expr = (
                pl.when(censor_a)
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            return [(frame.with_columns(k_expr), None)]
        if reason_col and ev_col and dl_col:
            if ctrl_col and ctrl_col == reason_col:
                late = (pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()).fill_null(False)
                f2 = frame.with_columns(
                    pl.when(late)
                    .then(pl.lit("reason_a"))
                    .otherwise(pl.lit("reason_b"))
                    .alias(reason_col)
                )
                return [(f2, None)]
            if ctrl_col and ctrl_col == dl_col:
                f2 = frame.with_columns(
                    pl.when(pl.col(reason_col) == "reason_a")
                    .then((pl.col(ev_col) - dt.timedelta(days=2)).cast(frame[dl_col].dtype))
                    .otherwise((pl.col(ev_col) + dt.timedelta(days=5)).cast(frame[dl_col].dtype))
                    .alias(dl_col)
                )
                return [(f2, None)]
            f2 = frame.with_columns(
                pl.when(pl.col(reason_col) == "reason_a")
                .then(pl.col(dl_col) + dt.timedelta(days=5))
                .otherwise(pl.col(dl_col) - dt.timedelta(days=2))
                .alias(ev_col)
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.NON_STATIONARY_TARGET:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                _, not_occ = pair
                st_expr = pl.lit(not_occ, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        if decision_col and ev_col and dl_col:
            mid = _window_midpoint(frame, decision_col, pf)
            if mid is not None:
                if (
                    ctrl_col
                    and ctrl_col == event_kind_col
                    and event_kind_col
                    and primary_kind is not None
                ):
                    censor_hi = (pl.col(decision_col) >= mid) & (pl.col(ev_col) <= pl.col(dl_col))
                    k_expr = (
                        pl.when(censor_hi)
                        .then(pl.lit(other_kind))
                        .otherwise(pl.lit(primary_kind))
                        .alias(event_kind_col)
                    )
                    return [(frame.with_columns(k_expr), None)]
                if ctrl_col and ctrl_col == dl_col:
                    f2 = frame.with_columns(
                        pl.when(pl.col(decision_col) >= mid)
                        .then((pl.col(ev_col) - dt.timedelta(days=2)).cast(frame[dl_col].dtype))
                        .otherwise(
                            (pl.col(ev_col) + dt.timedelta(days=5)).cast(frame[dl_col].dtype)
                        )
                        .alias(dl_col)
                    )
                    return [(f2, None)]
                if ctrl_col and ctrl_col == decision_col:
                    lo = frame[decision_col].min()
                    if isinstance(lo, dt.datetime):
                        early_ts = lo + dt.timedelta(days=5)
                        neg = (pl.col(ev_col).dt.date() <= pl.col(dl_col).dt.date()).fill_null(
                            False
                        )
                        f2 = frame.with_columns(
                            pl.when((pl.col(decision_col) >= mid) & neg)
                            .then(pl.lit(early_ts).cast(frame[decision_col].dtype))
                            .otherwise(pl.col(decision_col))
                            .alias(decision_col)
                        )
                        return [(f2, None)]
                f2 = frame.with_columns(
                    pl.when(pl.col(decision_col) >= mid)
                    .then(pl.col(dl_col) + dt.timedelta(days=5))
                    .otherwise(pl.col(dl_col) - dt.timedelta(days=2))
                    .alias(ev_col)
                )
                return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.DEGENERATE_OUTCOME:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                non_not_occ, _ = pair
                st_expr = pl.lit(non_not_occ, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        if (
            ctrl_col
            and ctrl_col == event_kind_col
            and event_kind_col
            and primary_kind is not None
            and ev_col
            and dl_col
        ):
            k_all_neg = (
                pl.when(pl.col(ev_col) <= pl.col(dl_col))
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            # При редком классе полная цензура может оставить < 100 строк на окно — пробуем
            # также частичную цензуру 90% и 97% строк `ev <= dl`.
            censor_90 = pl.Series([i % 10 != 0 for i in range(n)])
            censor_97 = pl.Series([i % 33 != 0 for i in range(n)])
            k_90 = (
                pl.when((pl.col(ev_col) <= pl.col(dl_col)) & censor_90)
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            k_97 = (
                pl.when((pl.col(ev_col) <= pl.col(dl_col)) & censor_97)
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            return [
                (frame.with_columns(k_all_neg), None),
                (frame.with_columns(k_90), None),
                (frame.with_columns(k_97), None),
            ]
        if ev_col and dl_col:
            if ctrl_col and ctrl_col == decision_col and decision_col and pf.split.windows:
                lo = frame[decision_col].min()
                if isinstance(lo, dt.datetime):
                    first_start = min(w.start_day for w in pf.split.windows)
                    cut = lo + dt.timedelta(days=first_start)
                    after_ev = (pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()).fill_null(
                        False
                    )
                    drop_pos = frame.with_columns(
                        pl.when((pl.col(decision_col) >= cut) & after_ev)
                        .then(pl.lit(lo).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    drop_neg = frame.with_columns(
                        pl.when((pl.col(decision_col) >= cut) & (~after_ev))
                        .then(pl.lit(lo).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    return [(drop_pos, None), (drop_neg, None)]
            if ctrl_col and ctrl_col == dl_col:
                low = frame.with_columns(
                    (pl.col(ev_col) + dt.timedelta(days=5)).cast(frame[dl_col].dtype).alias(dl_col)
                )
                high = frame.with_columns(
                    (pl.col(ev_col) - dt.timedelta(days=2)).cast(frame[dl_col].dtype).alias(dl_col)
                )
                return [(low, None), (high, None)]
            # Пробуем оба крайних случая (доля ~0.001 и ~0.999) — не зависит от positive_class.
            low = frame.with_columns((pl.col(dl_col) - dt.timedelta(days=2)).alias(ev_col))
            high = frame.with_columns((pl.col(dl_col) + dt.timedelta(days=5)).alias(ev_col))
            return [(low, None), (high, None)]
        return [(frame, None)]

    if expected is Finding.RATE_CONTRADICTS_EXPECTATION:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None and outcome.expected_positive_rate is not None:
                non_not_occ, not_occ = pair
                r_exp = outcome.expected_positive_rate
                within_exp = outcome.expected_within or 0.0
                after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
                drop_hits = (r_exp > within_exp) if after else ((1.0 - r_exp) > within_exp)
                target_st = non_not_occ if drop_hits else not_occ
                st_expr = pl.lit(target_st, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        if (
            ctrl_col
            and ctrl_col == event_kind_col
            and event_kind_col
            and primary_kind is not None
            and ev_col
            and dl_col
        ):
            r_exp = outcome.expected_positive_rate
            within_exp = outcome.expected_within or 0.0
            after = outcome.positive_class is PositiveClass.EVENT_AFTER_DEADLINE
            can_censor_hit = (
                True
                if r_exp is None
                else ((1.0 - r_exp) > within_exp if after else r_exp > within_exp)
            )
            if not can_censor_hit:
                k_all = pl.lit(primary_kind, dtype=pl.String).alias(event_kind_col)
                return [(frame.with_columns(k_all), None)]
            k_all_neg = (
                pl.when(pl.col(ev_col) <= pl.col(dl_col))
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            # При редком классе полная цензура может оставить < 100 строк на окно — пробуем
            # также частичную цензуру 90% и 97% строк `ev <= dl`.
            censor_90 = pl.Series([i % 10 != 0 for i in range(n)])
            censor_97 = pl.Series([i % 33 != 0 for i in range(n)])
            k_90 = (
                pl.when((pl.col(ev_col) <= pl.col(dl_col)) & censor_90)
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            k_97 = (
                pl.when((pl.col(ev_col) <= pl.col(dl_col)) & censor_97)
                .then(pl.lit(other_kind))
                .otherwise(pl.lit(primary_kind))
                .alias(event_kind_col)
            )
            return [
                (frame.with_columns(k_all_neg), None),
                (frame.with_columns(k_90), None),
                (frame.with_columns(k_97), None),
            ]
        if ev_col and dl_col:
            if ctrl_col and ctrl_col == decision_col and decision_col and pf.split.windows:
                lo = frame[decision_col].min()
                if isinstance(lo, dt.datetime):
                    first_start = min(w.start_day for w in pf.split.windows)
                    cut = lo + dt.timedelta(days=first_start)
                    after_ev = (pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()).fill_null(
                        False
                    )
                    drop_pos = frame.with_columns(
                        pl.when((pl.col(decision_col) >= cut) & after_ev)
                        .then(pl.lit(lo).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    drop_neg = frame.with_columns(
                        pl.when((pl.col(decision_col) >= cut) & (~after_ev))
                        .then(pl.lit(lo).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    return [(drop_pos, None), (drop_neg, None)]
            if ctrl_col and ctrl_col == dl_col:
                f_zero = frame.with_columns(
                    (pl.col(ev_col) + dt.timedelta(days=5)).cast(frame[dl_col].dtype).alias(dl_col)
                )
                f_one = frame.with_columns(
                    (pl.col(ev_col) - dt.timedelta(days=2)).cast(frame[dl_col].dtype).alias(dl_col)
                )
                return [(f_zero, None), (f_one, None)]
            # Крайние доли (0% и 100%) гарантируют расхождение даже при широком допуске вроде 0.495.
            f_zero = frame.with_columns((pl.col(dl_col) - dt.timedelta(days=2)).alias(ev_col))
            f_one = frame.with_columns((pl.col(dl_col) + dt.timedelta(days=5)).alias(ev_col))
            return [(f_zero, None), (f_one, None)]
        return [(frame, None)]

    if expected is Finding.UNSTABLE_FEATURE_RELATION:
        targets = [ctrl_col] if ctrl_col else [c.name for c in schema.usable_features()]
        if targets and decision_col and ev_col and dl_col:
            mid = _window_midpoint(frame, decision_col, pf)
            if mid is None:
                return [(frame, None)]
            pos = pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()
            tmp = _tmp_col(frame)
            noise = pl.Series(tmp, rng.normal(0.0, 0.4, n))
            updated = frame.with_columns(noise)
            for target in targets:
                if (
                    target in structural_cols
                    or target not in updated.columns
                    or not updated[target].dtype.is_numeric()
                ):
                    continue
                updated = updated.with_columns(
                    pl.when(pl.col(decision_col) < mid)
                    .then(pl.when(pos).then(1.0).otherwise(-1.0) + pl.col(tmp))
                    .otherwise(pl.when(pos).then(-1.0).otherwise(1.0) + pl.col(tmp))
                    .alias(target)
                )
            return [(updated.drop(tmp), None)]
        return [(frame, None)]

    if expected is Finding.INCOMPARABLE_SUPPORT:
        targets = [ctrl_col] if ctrl_col else [c.name for c in schema.usable_features()]
        if targets and decision_col:
            mid = _window_midpoint(frame, decision_col, pf)
            if mid is None:
                return [(frame, None)]
            updated = frame
            for target in targets:
                if (
                    target in structural_cols
                    or target not in updated.columns
                    or not updated[target].dtype.is_numeric()
                ):
                    continue
                updated = updated.with_columns(
                    pl.when(pl.col(decision_col) >= mid)
                    .then(pl.col(target).cast(pl.Float64) + 1000.0)
                    .otherwise(pl.col(target).cast(pl.Float64))
                    .alias(target)
                )
            return [(updated, None)]
        return [(frame, None)]

    if expected is Finding.FEATURE_SHIFT_IN_RESERVE:
        targets = [ctrl_col] if ctrl_col else [c.name for c in schema.usable_features()]
        if targets and decision_col:
            origin = frame[decision_col].min()
            if not isinstance(origin, dt.date):
                return [(frame, None)]
            res_start = origin + dt.timedelta(days=pf.split.reserve_from_day)
            updated = frame
            for target in targets:
                if target in structural_cols or target not in updated.columns:
                    continue
                if updated[target].dtype.is_numeric():
                    updated = updated.with_columns(
                        pl.when(pl.col(decision_col) >= res_start)
                        .then(pl.lit(999_999.0))
                        .otherwise(pl.col(target).cast(pl.Float64))
                        .alias(target)
                    )
                elif updated[target].dtype == pl.String:
                    updated = updated.with_columns(
                        pl.when(pl.col(decision_col) >= res_start)
                        .then(pl.lit("__dsx_reserve_shift__"))
                        .otherwise(pl.col(target))
                        .alias(target)
                    )
            return [(updated, None)]
        return [(frame, None)]

    if expected is Finding.DIRECTION_CONTRADICTS_DOMAIN:
        if ctrl_col:
            targets = [ctrl_col]
        else:
            targets = [c.name for c in schema.usable_features() if c.direction is not None]
        if targets and ev_col and dl_col:
            pos = pl.col(ev_col).dt.date() > pl.col(dl_col).dt.date()
            tmp = _tmp_col(frame)
            noise = pl.Series(tmp, rng.normal(0.0, 0.3, n))
            f_pos = frame.with_columns(noise)
            f_neg = frame.with_columns(noise)
            for target in targets:
                if (
                    target in structural_cols
                    or target not in frame.columns
                    or not frame[target].dtype.is_numeric()
                ):
                    continue
                f_pos = f_pos.with_columns(
                    (pl.when(pos).then(1.0).otherwise(-1.0) + pl.col(tmp)).alias(target)
                )
                f_neg = f_neg.with_columns(
                    (pl.when(pos).then(-1.0).otherwise(1.0) + pl.col(tmp)).alias(target)
                )
            return [(f_pos.drop(tmp), None), (f_neg.drop(tmp), None)]
        return [(frame, None)]

    if expected is Finding.FEATURE_WINDOW_OVERLAP:
        if entity_col:
            objs = pl.Series(entity_col, [f"obj_{i % 100:03d}" for i in range(n)])
            return [(frame.with_columns(objs), None)]
        return [(frame, None)]

    if expected is Finding.FEATURE_WINDOW_MISMATCH:
        if decision_col:
            if ctrl_col and ctrl_spec is not None:
                if ctrl_spec.role is Role.FEATURE:
                    target_cols = [ctrl_spec]
                elif ctrl_spec.role is Role.MEASURED_AT:
                    target_cols = [
                        c for c in schema.by_role(Role.FEATURE) if c.measured_at == ctrl_col
                    ]
                else:
                    target_cols = []
            else:
                target_cols = list(schema.by_role(Role.FEATURE))
            stale_by_meas: dict[str, int] = {}
            for col in target_cols:
                if col.measured_at and col.measured_at in frame.columns and col.window is not None:
                    # `bounds_days()[0]` отрицателен (начало окна в прошлом); выносим старше него.
                    start_age_days = -col.window.bounds_days()[0]
                    needed = math.ceil(start_age_days) + 30
                    prev = stale_by_meas.get(col.measured_at, 0)
                    stale_by_meas[col.measured_at] = max(prev, needed)
            updated = frame
            for meas_col, days in stale_by_meas.items():
                updated = updated.with_columns(
                    (pl.col(decision_col) - dt.timedelta(days=days)).alias(meas_col)
                )
            return [(updated, None)]
        return [(frame, None)]

    if expected is Finding.WINDOW_CLOCK_UNKNOWABLE:
        if decision_col:
            knowable = (
                next((c.name for c in schema.columns if c.role is Role.AVAILABLE_AT), None)
                or next((c.name for c in schema.columns if c.role is Role.MEASURED_AT), None)
                or decision_col
            )
            if ctrl_col:
                if (
                    ctrl_spec is not None
                    and ctrl_spec.role is Role.FEATURE
                    and ctrl_spec.window is not None
                ):
                    cols = [ctrl_spec]
                else:
                    cols = [
                        c
                        for c in schema.columns
                        if c.window
                        and c.window.clock
                        and (c.window.clock == ctrl_col or ctrl_col == knowable)
                    ]
            else:
                cols = list(schema.columns)
            updated = frame
            if (
                ctrl_col is not None
                and ctrl_col == knowable
                and knowable in updated.columns
                and any(
                    c.window
                    and c.window.clock
                    and c.window.clock != knowable
                    and c.window.clock in updated.columns
                    for c in cols
                )
            ):
                if knowable == decision_col:
                    # Сдвигаем только `decision_col` на +1 секунду: `clock < decision_col`
                    # при сохранённом порядке `decision_col < event_at` и без мутации `clock`.
                    later = (pl.col(decision_col) + dt.timedelta(seconds=1)).cast(
                        updated[decision_col].dtype
                    )
                    return [(updated.with_columns(later.alias(decision_col)), None)]
                later = (pl.col(decision_col) + dt.timedelta(days=15)).cast(
                    updated[knowable].dtype
                )
                return [(updated.with_columns(later.alias(knowable)), None)]
            for col in cols:
                if col and col.window and col.window.clock:
                    clk = col.window.clock
                    if clk != knowable and clk in updated.columns:
                        earlier = (pl.col(knowable) - dt.timedelta(days=15)).cast(
                            updated[clk].dtype
                        )
                        updated = updated.with_columns(earlier.alias(clk))
            return [(updated, None)]
        return [(frame, None)]

    if expected is Finding.PREMISE_MISMATCH:
        variants: list[tuple[pl.DataFrame, dt.datetime | None]] = []
        allow_status = ctrl_col is None or (ctrl_spec is not None and ctrl_spec.role is Role.STATUS)
        allow_stream = ctrl_col is None or (
            ctrl_spec is not None and ctrl_spec.role is Role.DECISION_TIME
        )
        if allow_status and status_col and task.has_process:
            const_status = pl.lit(primary_status, dtype=pl.String).alias(status_col)
            variants.append((frame.with_columns(const_status), None))
        if allow_status and status_col and not task.has_process:
            vals = [primary_status if i % 2 == 0 else other_status for i in range(n)]
            alt_status = pl.Series(status_col, vals, dtype=pl.String)
            variants.append((frame.with_columns(alt_status), None))
        if allow_stream and decision_col and task.is_stream:
            lo = frame[decision_col].min()
            variants.append((frame.with_columns(pl.lit(lo).alias(decision_col)), None))
        if allow_stream and decision_col and not task.is_stream:
            variants.append((frame, None))
        return variants or [(frame, None)]

    if expected is Finding.UNDECLARED_COLUMN:
        # Если указана конкретная объявленная колонка — S8 не может сработать на ней.
        if ctrl_col is not None:
            return [(frame, None)]
        return [(frame.with_columns(pl.lit(1).alias(_tmp_col(frame, "__undeclared_probe_"))), None)]

    if expected is Finding.UNUSABLE_TRAINING_PART:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                non_not_occ, _ = pair
                st_expr = pl.lit(non_not_occ, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        if (
            ctrl_col
            and ctrl_col == event_kind_col
            and event_kind_col
            and primary_kind is not None
        ):
            k_vals = [primary_kind if i == 0 else other_kind for i in range(n)]
            return [(frame.with_columns(pl.Series(event_kind_col, k_vals)), None)]
        if ctrl_col and ctrl_col == ev_col and ev_col and decision_col:
            f2 = frame.with_columns(
                (pl.col(decision_col) - dt.timedelta(days=1))
                .cast(frame[ev_col].dtype)
                .alias(ev_col)
            )
            return [(f2, None)]
        if ctrl_col and ctrl_col == dl_col and dl_col:
            null_dl = pl.lit(None, dtype=frame[dl_col].dtype).alias(dl_col)
            return [(frame.with_columns(null_dl), None)]
        if decision_col:
            lo, hi = frame[decision_col].min(), frame[decision_col].max()
            if not isinstance(lo, dt.datetime) or not isinstance(hi, dt.datetime):
                return [(frame, None)]
            first_start = min(w.start_day for w in pf.split.windows)
            cut = lo + dt.timedelta(days=first_start)
            # Сохраняем одну строку-якорь на `lo` (чтобы сетка окон не сдвинулась), остальные
            # дооконные строки переносим в `hi` — меняется строго одна колонка `decision_col`.
            row_idx = pl.Series(range(n))
            lo_idx = next((i for i, v in enumerate(frame[decision_col].to_list()) if v == lo), 0)
            move_train = (pl.col(decision_col) < cut) & (row_idx != lo_idx)
            f2 = frame.with_columns(
                pl.when(move_train)
                .then(pl.lit(hi).cast(frame[decision_col].dtype))
                .otherwise(pl.col(decision_col))
                .alias(decision_col)
            )
            return [(f2, None)]
        return [(frame, None)]

    if expected is Finding.NO_RESERVED_MEASUREMENT_SAMPLE:
        candidates_p5: list[tuple[pl.DataFrame, dt.datetime | None]] = [(frame, None)]
        if decision_col:
            lo, hi = frame[decision_col].min(), frame[decision_col].max()
            if isinstance(lo, dt.datetime) and isinstance(hi, dt.datetime):
                last_stop = max(w.stop_day for w in pf.split.windows)
                res_day = pf.split.reserve_from_day
                res_until_day = pf.split.reserve_until_day
                res_from = lo + dt.timedelta(days=res_day)
                if res_day > last_stop:
                    gap_ts = lo + dt.timedelta(days=last_stop) + dt.timedelta(hours=1)
                    shifted = frame.with_columns(
                        pl.when(pl.col(decision_col) >= res_from)
                        .then(pl.lit(gap_ts).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    candidates_p5.append((shifted, None))
                if res_until_day is not None and res_until_day > res_day:
                    res_until = lo + dt.timedelta(days=res_until_day)
                    beyond_ts = res_until + dt.timedelta(hours=1)
                    in_res = (pl.col(decision_col) >= res_from) & (
                        pl.col(decision_col) < res_until
                    )
                    carved = frame.with_columns(
                        pl.when(in_res)
                        .then(pl.lit(beyond_ts).cast(frame[decision_col].dtype))
                        .otherwise(pl.col(decision_col))
                        .alias(decision_col)
                    )
                    candidates_p5.append((carved, None))
        return candidates_p5

    if expected is Finding.UNUSABLE_MEASURED_PART:
        if ctrl_col and ctrl_col == status_col and status_col:
            pair = _status_toggle_pair(outcome)
            if pair is not None:
                non_not_occ, _ = pair
                st_expr = pl.lit(non_not_occ, dtype=pl.String).alias(status_col)
                return [(frame.with_columns(st_expr), None)]
            return [(frame, None)]
        if (
            ctrl_col
            and ctrl_col == event_kind_col
            and event_kind_col
            and primary_kind is not None
        ):
            k_vals = [primary_kind if i == 0 else other_kind for i in range(n)]
            return [(frame.with_columns(pl.Series(event_kind_col, k_vals)), None)]
        if ctrl_col and ctrl_col == ev_col and ev_col and decision_col:
            f2 = frame.with_columns(
                (pl.col(decision_col) - dt.timedelta(days=1))
                .cast(frame[ev_col].dtype)
                .alias(ev_col)
            )
            return [(f2, None)]
        if ctrl_col and ctrl_col == dl_col and dl_col:
            null_dl = pl.lit(None, dtype=frame[dl_col].dtype).alias(dl_col)
            return [(frame.with_columns(null_dl), None)]
        if decision_col:
            lo, hi = frame[decision_col].min(), frame[decision_col].max()
            if isinstance(lo, dt.datetime) and isinstance(hi, dt.datetime):
                vals_dec = frame[decision_col].to_list()
                hi_idx = next((i for i, v in enumerate(vals_dec) if v == hi), 0)
                new_dec = [hi if i == hi_idx else lo for i in range(n)]
                f2 = frame.with_columns(
                    pl.Series(decision_col, new_dec, dtype=frame[decision_col].dtype)
                )
                return [(f2, None)]
        return [(frame, None)]

    return [(frame, None)]


def _probe_full_form(
    expected: Finding,
    relevant_reqs: set[str],
    control: dict[str, Any],
    form: dict[str, Any],
) -> tuple[bool, list[str], list[str]]:
    """Проба на полной форме: штатный `ProjectForm.model_validate` + `dsx.runner.run`."""
    skipped_reasons: list[str] = []
    errors: list[str] = []

    pf, form_err = _build_project_form(form, control)
    if form_err is not None or pf is None:
        return False, skipped_reasons, [form_err or "не удалось разобрать формуляр проекта"]

    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()

    ctrl_col = control.get("column") if isinstance(control.get("column"), str) else None
    if ctrl_col is not None and not _column_participates_in_finding(
        expected, ctrl_col, schema, outcome, task
    ):
        spec = schema.get(ctrl_col)
        role_label = spec.role.value if spec is not None else "?"
        return (
            False,
            skipped_reasons,
            [
                f"колонка {ctrl_col!r} с ролью {role_label!r} не участвует в проверке "
                f"{expected.value!r}"
            ],
        )

    try:
        base_frame = _synthesize_frame(pf, schema, outcome, task, expected, ctrl_col)
        candidates = _inject_data_defect(
            base_frame, pf, schema, outcome, task, expected, ctrl_col
        )
    except (pl.exceptions.PolarsError, ValueError, OverflowError) as exc:
        return False, skipped_reasons, [str(exc)]

    # Для не-декларативного `column`-контроля проверяем, что сигнал не горел на `base_frame`
    # до внесения дефекта (или что мутация породила новый сигнал, отсутствовавший в базе).
    check_base_causal = (
        ctrl_col is not None
        and expected not in _DECLARATIVE_FINDINGS
        and expected not in _COLUMN_SCOPED_FINDINGS
    )
    base_signal_details: set[str] | None = None
    if check_base_causal:
        try:
            base_res = runner.run(pf, base_frame)
            base_signal_details = {
                s.detail for s in base_res.checks.signals if s.finding is expected
            }
        except (
            pl.exceptions.PolarsError,
            ValidationError,
            UnsupportedTask,
            OutcomeContractError,
            LabelError,
            ValueError,
            TypeError,
        ):
            base_signal_details = None

    for frame, _ in candidates:
        try:
            result = runner.run(pf, frame)
        except (
            pl.exceptions.PolarsError,
            ValidationError,
            UnsupportedTask,
            OutcomeContractError,
            LabelError,
            ValueError,
            TypeError,
        ) as exc:
            errors.append(str(exc))
            continue

        report = result.checks
        matched_signals = [
            s
            for s in report.signals
            if s.finding is expected
            and (
                ctrl_col is None
                or expected not in _COLUMN_SCOPED_FINDINGS
                or _signal_matches_column(expected, ctrl_col, s.detail, schema=schema)
            )
        ]
        if matched_signals:
            if base_signal_details is not None and base_signal_details:
                # Сигнал уже горел до инъекции: засчитываем только если появились новые
                # (например, второе окно в P8/P9), иначе это свойство формы/сплита.
                new_details = {s.detail for s in matched_signals} - base_signal_details
                if not new_details or len(matched_signals) <= len(base_signal_details):
                    continue
            return True, skipped_reasons, errors

        for skipped in report.skipped:
            if skipped.requirement in relevant_reqs:
                reason = _format_skipped_reason(skipped)
                if reason not in skipped_reasons:
                    skipped_reasons.append(reason)

    return False, skipped_reasons, errors


def _known_silence_note(
    expected: Finding, control: dict[str, Any], form: dict[str, Any]
) -> str | None:
    if not isinstance(form, dict):
        return None
    rule = KNOWN_SILENCE_NOTES.get(expected)
    col_name = control.get("column")
    if rule is None or not col_name:
        return None
    field, why = rule
    raw_columns = form.get("columns")
    if not isinstance(raw_columns, list):
        return None
    columns = {
        c["name"]: c for c in raw_columns if isinstance(c, dict) and isinstance(c.get("name"), str)
    }
    decision = next(
        (
            c["name"]
            for c in raw_columns
            if isinstance(c, dict) and c.get("role") == Role.DECISION_TIME.value
        ),
        None,
    )
    col = columns.get(col_name)
    if col and decision and col.get(field) == decision:
        return f"{field}={decision!r} — {why}"
    return None


def _format_skipped_reason(skipped: Any) -> str:
    if skipped.unmet:
        unmet = ", ".join(p.value for p in sorted(skipped.unmet, key=lambda p: p.value))
        return f"{skipped.requirement} пропущена (не выполнены предпосылки: {unmet})"
    if skipped.reason:
        return f"{skipped.requirement} пропущена ({skipped.reason})"
    return f"{skipped.requirement} пропущена"


def probe_control_reachability(control: dict[str, Any], form: dict[str, Any]) -> str | None:
    """Проверить достижимость ожидаемой находки контроля на мире той же формы.

    Возвращает `None`, если настоящее ядро `run_checks(ALL_CHECKS, ...)` порождает
    `control['expect']` на синтетических данных, построенных под схему формы.
    Иначе возвращает диагностическую строку отказа.
    """
    name = str(control.get("name") or "<без имени>")
    if "column" in control and control["column"] is not None:
        raw_col = control["column"]
        if not isinstance(raw_col, str) or not raw_col.strip():
            return (
                f"{name}: имя колонки `column` должно быть непустой строкой, "
                f"получено {raw_col!r}"
            )
    raw_expect = control.get("expect")
    if not isinstance(raw_expect, str) or not raw_expect.strip():
        return f"{name}: не указана ожидаемая находка `expect`"

    try:
        expected = Finding(raw_expect)
    except ValueError:
        return f"{name}: неизвестный вид находки {raw_expect!r} — ни одна проверка ядра её не ищет"

    relevant_checks = [c for c in ALL_CHECKS if expected in c.detects]
    if not relevant_checks:
        return (
            f"{name}: ждёт {expected.value!r}, но ни одна проверка из `ALL_CHECKS` "
            "не порождает эту находку — в `control-run.md` она недостижима"
        )
    relevant_reqs = {c.requirement for c in relevant_checks}

    has_mechanism = any(
        not b.case.expectation.is_negative_control and expected in b.case.expectation.findings
        for b in ALL
    )
    if not has_mechanism:
        return (
            f"{name}: ждёт {expected.value!r}, но в стенде нет механизма воспроизведения "
            "этой находки через `ALL_CHECKS`"
        )

    ok, skipped_reasons, errors = _probe_full_form(expected, relevant_reqs, control, form)

    if ok:
        return None

    col_label = f" от {control['column']!r}" if control.get("column") else ""
    note = None if errors else _known_silence_note(expected, control, form)
    if note:
        return f"{name}: ждёт {expected.value!r}{col_label}, но {note}"
    if skipped_reasons:
        return (
            f"{name}: ждёт {expected.value!r}{col_label}, но на пробе стенда той же формы "
            + "; ".join(skipped_reasons)
        )
    if errors:
        return (
            f"{name}: ждёт {expected.value!r}{col_label}, но проба на форме невозможна — "
            + errors[0]
        )
    return (
        f"{name}: ждёт {expected.value!r}{col_label}, но на пробе стенда той же формы "
        "ни одна проверка ядра не сработала — находка недостижима при этом объявлении"
    )
