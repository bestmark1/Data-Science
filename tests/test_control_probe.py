"""Проба подключения контроля на мире стенда той же формы (DS-005)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protocol.preflight import (  # noqa: E402
    CONTROL_RUN,
    EMPTY_BIT,
    FROM_CASE,
    SEALED,
    OutOfOrder,
    _fingerprint,
    guarded,
    preflight,
    unreachable_controls,
)
from protocol.probe import probe_control_reachability  # noqa: E402

from dsx.evals.case import Finding  # noqa: E402
from dsx.evals.registry import ALL  # noqa: E402

ALL_REGISTRY_FINDINGS = sorted(
    {
        finding
        for bundle in ALL
        if not bundle.case.expectation.is_negative_control
        for finding in bundle.case.expectation.findings
    },
    key=lambda f: f.value,
)


def _base_form(**overrides: object) -> dict:
    form: dict = {
        "title": "Проба формы DS-005",
        "observed_until": "2025-08-31T00:00:00",
        "observed_until_source": "тестовая форма пробы",
        "columns": [
            {"name": "order_id", "role": "entity_id"},
            {"name": "received_at", "role": "decision_time", "temporal": "instant"},
            {
                "name": "due_on",
                "role": "deadline",
                "temporal": "date",
                "value_as_of": "received_at",
            },
            {"name": "closed_at", "role": "outcome_component", "temporal": "instant"},
            {"name": "state", "role": "status"},
            {
                "name": "amount",
                "role": "feature",
                "availability": "at_decision",
                "value_as_of": "received_at",
                "source_of_claim": "форма",
            },
            {
                "name": "group_col",
                "role": "ignored",
            },
            {
                "name": "revised_col",
                "role": "feature",
                "availability": "at_decision",
                "value_as_of": "closed_at",
                "source_of_claim": "форма",
            },
        ],
        "task": {
            "target_kind": "binary",
            "outcome_timing": "delayed",
            "has_process": True,
            "is_stream": True,
            "object_lifetime": "one_shot",
        },
        "outcome": {
            "event_column": "closed_at",
            "deadline_column": "due_on",
            "comparison": "by_date",
            "positive_class": "event_after_deadline",
            "event_name": "событие",
            "deadline_name": "назначенный срок",
            "expected_positive_rate": 0.25,
            "expected_within": 0.05,
            "degenerate_beyond": 0.01,
            "missing_causes": [
                {
                    "name": "событие не произошло",
                    "meaning": "not_occurred",
                    "status_value": "completed",
                },
                {
                    "name": "исключён из обработки",
                    "meaning": "excluded",
                    "status_value": "aborted",
                },
            ],
        },
        "split": {
            "windows": [
                {"name": "w0", "start_day": 296, "stop_day": 339},
                {"name": "w1", "start_day": 339, "stop_day": 382},
                {"name": "w2", "start_day": 382, "stop_day": 425},
            ],
            "reserve_from_day": 474,
        },
        "assumptions": [
            {
                "statement": "синтетическая форма для проверки пробы",
                "basis": "document",
                "author": "тест",
                "consequence": "используется только в unit-тестах",
                "evidence": "тестовая форма DS-005",
            }
        ],
    }
    for key, val in overrides.items():
        if key == "outcome" and isinstance(val, dict):
            merged = dict(form["outcome"])
            if "expected_positive_rate" not in val:
                merged.pop("expected_positive_rate", None)
                merged.pop("expected_within", None)
            merged.update(val)
            form["outcome"] = merged
        else:
            form[key] = val
    return form


# --- Покрытие всех 40 видов находок стенда -----------------------------------

RUNNER_PREVENTED_FINDINGS = frozenset(
    {
        Finding.FEATURE_WINDOW_OVERLAP,
        Finding.UNDECLARED_TEMPORAL_KIND,
    }
)
RUNNER_REACHABLE_FINDINGS = [
    f for f in ALL_REGISTRY_FINDINGS if f not in RUNNER_PREVENTED_FINDINGS
]


def _compatible_form_for(finding: Finding) -> dict:
    """Собрать валидную `ProjectForm`, совместимую с достижимой находкой `finding`."""
    form = _base_form()
    if finding is Finding.COMPETING_KINDS_COLLAPSED:
        form["columns"].append({"name": "kind", "role": "event_kind"})
    elif finding is Finding.SIMULTANEITY_UNDECLARED:
        form["task"]["target_kind"] = "competing"
        form["outcome"]["primary_kind"] = "failure"
        form["columns"].append({"name": "kind", "role": "event_kind"})
    elif finding is Finding.SURROGATE_KEY_AS_ENTITY:
        form["columns"].append({"name": "nk", "role": "natural_key"})
    elif finding is Finding.DIRECTION_CONTRADICTS_DOMAIN:
        for col in form["columns"]:
            if col["name"] == "amount":
                col["direction"] = "increases"
    elif finding is Finding.FEATURE_WINDOW_MISMATCH:
        form["columns"].append({"name": "meas_at", "role": "measured_at", "temporal": "instant"})
        for col in form["columns"]:
            if col["name"] == "amount":
                col["measured_at"] = "meas_at"
                col["window_lookback_days"] = 7
                col["window_source"] = "форма"
    elif finding is Finding.GROUP_OVERLAP_ACROSS_SPLITS:
        for col in form["columns"]:
            if col["name"] == "group_col":
                col["role"] = "group_id"
    elif finding is Finding.MIXED_TEMPORAL_COMPARISON:
        form["outcome"]["comparison"] = "direct"
        for col in form["columns"]:
            if col["name"] in ("due_on", "closed_at"):
                col["temporal"] = "month"
    elif finding is Finding.OBSERVATION_REASON_MATTERS:
        form["columns"].append({"name": "reason", "role": "observation_reason"})
    elif finding is Finding.OUTCOME_COMPONENT_AS_FEATURE:
        for col in form["columns"]:
            if col["name"] == "closed_at":
                col["role"] = "feature"
                col["availability"] = "after"
                col["source_of_claim"] = "форма"
    elif finding is Finding.UNDECLARED_AVAILABILITY:
        form["columns"].append({"name": "unavail_feat", "role": "feature"})
    elif finding is Finding.UNDECLARED_FEATURE_WINDOW:
        form["task"]["object_lifetime"] = "recurring"
    elif finding is Finding.WINDOW_CLOCK_UNKNOWABLE:
        form["columns"].append({"name": "clock_col", "role": "ignored", "temporal": "instant"})
        for col in form["columns"]:
            if col["name"] == "amount":
                col["window_lookback_days"] = 7
                col["window_clock"] = "clock_col"
                col["window_source"] = "форма"
    elif finding is Finding.WINDOWS_OVERLAP:
        form["split"]["windows"] = [
            {"name": "w0", "start_day": 296, "stop_day": 360},
            {"name": "w1", "start_day": 330, "stop_day": 400},
        ]
    return form


@pytest.mark.parametrize("finding", RUNNER_REACHABLE_FINDINGS, ids=lambda f: f.value)
def test_every_registry_finding_passes_probe_without_contradictions(finding: Finding) -> None:
    """На согласованной `ProjectForm` все 38 достижимых через `dsx.runner.run` находок проходят."""
    control = {"name": "К-1", "expect": finding.value}

    assert probe_control_reachability(control, _compatible_form_for(finding)) is None


@pytest.mark.parametrize("finding", sorted(RUNNER_PREVENTED_FINDINGS, key=lambda f: f.value))
def test_runner_prevented_registry_findings_are_honestly_refused(finding: Finding) -> None:
    """2 находки из `ALL` перехватываются в `dsx.runner.run` до `run_checks` и отвергаются."""
    form = _base_form()
    if finding is Finding.FEATURE_WINDOW_OVERLAP:
        form["task"]["object_lifetime"] = "recurring"
        for col in form["columns"]:
            if col["role"] == "feature":
                col["window_lookback_days"] = 30
                col["window_source"] = "форма"
    elif finding is Finding.UNDECLARED_TEMPORAL_KIND:
        for col in form["columns"]:
            if col["name"] == "due_on":
                col.pop("temporal", None)

    assert probe_control_reachability({"name": "К-1", "expect": finding.value}, form) is not None


def test_empty_and_columns_only_forms_are_refused() -> None:
    """Пустой и неполный (`columns`-only) формуляры всегда отвергаются `ProjectForm`."""
    ctrl = {"name": "К-1", "expect": "duplicate_rows"}
    assert probe_control_reachability(ctrl, {}) is not None
    assert (
        probe_control_reachability(
            ctrl,
            {
                "columns": [
                    {"name": "id", "role": "entity_id"},
                    {"name": "t", "role": "decision_time"},
                    {"name": "s", "role": "status"},
                ]
            },
        )
        is not None
    )


# --- Неизвестные и не-проверяемые находки ------------------------------------


def test_unknown_expect_name_is_refused() -> None:
    reason = probe_control_reachability(
        {"name": "К-1", "expect": "not_a_real_finding_name"}, _base_form()
    )

    assert reason is not None
    assert "неизвестный вид находки" in reason


@pytest.mark.parametrize(
    "runtime_finding",
    [
        Finding.SAMPLE_ALREADY_SPENT.value,
        Finding.ROW_INFLATION_ON_JOIN.value,
        Finding.JOIN_WITHOUT_DECLARED_GRAIN.value,
    ],
)
def test_findings_outside_all_checks_are_refused(runtime_finding: str) -> None:
    reason = probe_control_reachability({"name": "К-1", "expect": runtime_finding}, _base_form())

    assert reason is not None
    assert "ALL_CHECKS" in reason


# --- Предпосылки задачи (task) -----------------------------------------------


@pytest.mark.parametrize(
    ("finding", "flag"),
    [
        ("status_timestamp_conflict", "has_process"),
        ("post_treatment_missingness", "has_process"),
        ("missing_period", "is_stream"),
        ("truncated_tail", "is_stream"),
    ],
)
def test_disabled_task_premise_is_refused_and_enabled_passes(finding: str, flag: str) -> None:
    disabled_task = dict(_base_form()["task"], **{flag: False})
    enabled_task = dict(_base_form()["task"], **{flag: True})
    control = {"name": "К-1", "expect": finding}

    refused = probe_control_reachability(control, _base_form(task=disabled_task))
    accepted = probe_control_reachability(control, _base_form(task=enabled_task))

    assert refused is not None
    assert "пропущена" in refused
    assert accepted is None


# --- Объявления контракта исхода (outcome) -----------------------------------


def test_rate_contradicts_expectation_requires_declared_expectation() -> None:
    control = {"name": "К-1", "expect": "rate_contradicts_expectation"}
    without_rate = _base_form(outcome={"comparison": "by_date"})
    with_rate = _base_form(
        outcome={
            "comparison": "by_date",
            "expected_positive_rate": 0.85,
            "expected_within": 0.05,
        }
    )

    assert probe_control_reachability(control, without_rate) is not None
    assert probe_control_reachability(control, with_rate) is None


def test_mixed_temporal_comparison_refused_under_by_date_and_passes_for_month_granularity() -> None:
    """r8 P1 #1: при `direct`+date/instant и `by_date` — отказ; при `month`/`month` — проходит."""
    control = {"name": "К-1", "expect": "mixed_temporal_comparison"}
    by_date = _base_form(outcome={"comparison": "by_date"})
    direct = _base_form(outcome={"comparison": "direct"})
    both_month = _base_form(outcome={"comparison": "by_date"})
    for col in both_month["columns"]:
        if col["name"] in ("deadline_on", "closed_at"):
            col["temporal"] = "month"

    assert probe_control_reachability(control, by_date) is not None
    assert probe_control_reachability(control, direct) is not None
    assert probe_control_reachability(control, both_month) is None


# --- Объявления контрольной колонки ------------------------------------------


def test_value_revised_after_decision_refused_on_decision_time_and_missing_col() -> None:
    form = _base_form()
    same_as_decision = {
        "name": "К-2",
        "column": "amount",
        "role": "feature",
        "expect": "value_revised_after_decision",
    }
    later_column = {
        "name": "К-2",
        "column": "revised_col",
        "role": "feature",
        "expect": "value_revised_after_decision",
    }
    ghost_form = _base_form()
    ghost_form["columns"] = [
        {**c, "value_as_of": "no_such_timestamp"} if c["name"] == "amount" else c
        for c in ghost_form["columns"]
    ]

    refused_same = probe_control_reachability(same_as_decision, form)
    refused_ghost = probe_control_reachability(same_as_decision, ghost_form)
    accepted = probe_control_reachability(later_column, form)

    assert refused_same is not None
    assert "premise_check.py" in refused_same
    assert refused_ghost is not None
    assert accepted is None


def test_direction_contradicts_domain_requires_declared_direction() -> None:
    control = {
        "name": "К-1",
        "column": "amount",
        "role": "feature",
        "expect": "direction_contradicts_domain",
    }
    without_dir = _base_form()
    with_dir = _base_form()
    with_dir["columns"] = [
        {**c, "direction": "increases"} if c["name"] == "amount" else c
        for c in with_dir["columns"]
    ]

    assert probe_control_reachability(control, without_dir) is not None
    assert probe_control_reachability(control, with_dir) is None


def test_feature_after_decision_refused_when_control_role_is_ignored() -> None:
    form = _base_form()
    ignored = {
        "name": "К-1",
        "column": "amount",
        "role": "ignored",
        "expect": "feature_after_decision",
    }
    as_feature = {
        "name": "К-1",
        "column": "amount",
        "role": "feature",
        "expect": "feature_after_decision",
    }

    assert probe_control_reachability(ignored, form) is not None
    assert probe_control_reachability(as_feature, form) is None


def test_undeclared_group_refused_when_control_role_is_group_id() -> None:
    form = _base_form()
    already_declared = {
        "name": "К-2",
        "column": "group_col",
        "role": "group_id",
        "expect": "undeclared_group",
    }
    hidden_group = {
        "name": "К-2",
        "column": "group_col",
        "role": "ignored",
        "expect": "undeclared_group",
    }

    assert probe_control_reachability(already_declared, form) is not None
    assert probe_control_reachability(hidden_group, form) is None


def test_undeclared_feature_window_refused_when_window_is_already_declared() -> None:
    control = {
        "name": "К-1",
        "column": "amount",
        "role": "feature",
        "expect": "undeclared_feature_window",
    }
    recurring_task = dict(_base_form()["task"], object_lifetime="recurring")
    without_window = _base_form(task=recurring_task)
    with_window = _base_form(task=recurring_task)
    with_window["columns"] = [
        {
            **c,
            "window_lookback_days": 30,
            "window_lag_days": 1,
            "window_source": "форма",
            "window_clock": "received_at",
        }
        if c["name"] == "amount"
        else c
        for c in with_window["columns"]
    ]

    assert probe_control_reachability(control, with_window) is not None
    assert probe_control_reachability(control, without_window) is None


def test_missing_control_column_in_form_is_refused() -> None:
    reason = probe_control_reachability(
        {"name": "К-1", "column": "ghost_col", "role": "feature", "expect": "sentinel_as_value"},
        _base_form(),
    )

    assert reason is not None
    assert "отсутствует в формуляре" in reason


@pytest.mark.parametrize(
    "finding", ["undeclared_group", "surrogate_key_as_entity", "duplicate_rows"]
)
def test_columnless_controls_pass_on_compatible_form(finding: str) -> None:
    form = _base_form()
    if finding == "surrogate_key_as_entity":
        # A2 требует объявленный natural_key; без него честно отказывает.
        assert probe_control_reachability({"name": "К-1", "expect": finding}, form) is not None
        form["columns"].append({"name": "obj_key", "role": "natural_key"})
    assert probe_control_reachability({"name": "К-1", "expect": finding}, form) is None


# --- Сквозной preflight + guarded + снятые контроли --------------------------


def _full_case_dir(tmp_path: Path, form_yaml: str, controls_yaml: str) -> tuple[Path, Path]:
    project = tmp_path / "проба"
    project.mkdir()
    (project / "project.yaml").write_text(form_yaml, encoding="utf-8")
    (project / "manifest.yaml").write_text("source: проба\n", encoding="utf-8")
    (project / SEALED).write_text("контроль\n", encoding="utf-8")
    (project / EMPTY_BIT).write_text("0\n", encoding="utf-8")
    analogs_yaml = (
        "```yaml\nproject: проба\nanalogs:\n"
        "  date: 2026-12-01\n"
        "  queries:\n"
        "    github: ['q1']\n"
        "    kaggle: ['q2']\n"
        "    openml: ['q3']\n"
        "  found: []\n"
        "  taken: []\n"
        "  rejected: []\n"
        "  pitfalls: []\n"
        "```\n"
    )
    (project / "analogs.md").write_text(analogs_yaml, encoding="utf-8")
    digests = (
        f"Отпечаток бита пустоты: **{_fingerprint(project / EMPTY_BIT)!r}**\n".replace("'", "`")
        + f"Отпечаток ответа: **{_fingerprint(project / SEALED)!r}**\n".replace("'", "`")
    )
    challenger_yaml = (
        "```yaml\nproject: проба\nchallenger:\n  none: 'тестовый случай пробы'\n```\n"
    )
    prereg = tmp_path / f"prereg-case-{FROM_CASE}.md"
    prereg.write_text(digests + analogs_yaml + challenger_yaml + controls_yaml, encoding="utf-8")
    return project, prereg


def test_guarded_stops_before_builder_on_unreachable_task_finding(tmp_path: Path) -> None:
    bad_dict = _base_form()
    bad_dict["task"]["has_process"] = False
    form_bad = yaml.safe_dump(bad_dict, allow_unicode=True, sort_keys=False)
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, expect: status_timestamp_conflict, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, form_bad, controls)

    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder) as exc:
        guarded(project, prereg, build)

    assert calls == 0, "построитель не должен вызываться при недостижимой находке контроля"
    assert "недостижимой" in str(exc.value)
    assert "A5" in str(exc.value)

    # Обратный исход: включаем has_process: true → построитель вызывается.
    ok_dict = _base_form()
    ok_dict["task"]["has_process"] = True
    (project / "project.yaml").write_text(
        yaml.safe_dump(ok_dict, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    guarded(project, prereg, build)
    assert calls == 1


def test_spent_control_with_clean_role_ignored_is_not_falsely_refused(tmp_path: Path) -> None:
    """После снятия контроля колонка возвращена в `clean_role: ignored` — проба не должна врать."""
    form_dict = _base_form()
    form_dict["columns"].append(
        {
            "name": "leak_col",
            "role": "ignored",
            "availability": "at_decision",
            "source_of_claim": "проба",
        }
    )
    form_after_removal = yaml.safe_dump(form_dict, allow_unicode=True, sort_keys=False)
    controls_spent = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, column: leak_col, role: feature, clean_role: ignored,\n"
        "     expect: feature_after_decision, basis: plant}\n"
        "spent_controls:\n"
        "  - {name: К-1, fired: true, outcome: 'снят'}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, form_after_removal, controls_spent)
    assert unreachable_controls(prereg, project / "project.yaml") == []

    # Проверим и сам `preflight` с валидным control-run.md.
    from protocol.preflight import _control_roles, _form_identity

    (project / "report").mkdir()
    (project / "report" / CONTROL_RUN).write_text(
        f"case: {FROM_CASE}\n"
        "findings: [feature_after_decision]\n"
        f"form: {_form_identity(project / 'project.yaml', _control_roles(prereg))}\n"
        f"manifest: {_fingerprint(project / 'manifest.yaml')}\n",
        encoding="utf-8",
    )
    preflight(project, prereg)


# --- Регрессии по 11 находкам независимого ревью DS-005 (r1) -----------------


def _example_form() -> dict:
    import yaml

    path = ROOT / "examples" / "synthetic-delay" / "project.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_flat_window_fields_refuse_undeclared_window_and_known_clock() -> None:
    """P1 #1: штатные плоские поля окон project.yaml читаются через ColumnForm."""
    form = _example_form()
    form["task"]["object_lifetime"] = "recurring"
    for col in form["columns"]:
        if col["role"] == "feature":
            col["window_lookback_days"] = 30
            col["window_source"] = "project"
            col["window_clock"] = "decided_at"

    for expect in ("undeclared_feature_window", "window_clock_unknowable"):
        control = {"name": "К-1", "column": "size", "role": "feature", "expect": expect}
        assert probe_control_reachability(control, form) is not None


def test_post_treatment_missingness_refused_for_ignored_column() -> None:
    """P1 #2: дефекты без изменения схемы (A11) учитывают роль контрольной колонки."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["role"] = "ignored"
            col["availability"] = "unknown"
            col.pop("source_of_claim", None)

    refused = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "ignored",
            "expect": "post_treatment_missingness",
        },
        form,
    )
    accepted = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "feature",
            "expect": "post_treatment_missingness",
        },
        _example_form(),
    )

    assert refused is not None
    assert accepted is None


def test_outcome_component_as_feature_refused_for_regular_feature() -> None:
    """P1 #3: обычный признак `size` не маппится на `event_at` при проверке C6."""
    form = _example_form()
    regular = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "outcome_component_as_feature",
    }
    actual_component = {
        "name": "К-1",
        "column": "event_at",
        "role": "feature",
        "expect": "outcome_component_as_feature",
    }

    assert probe_control_reachability(regular, form) is not None
    assert probe_control_reachability(actual_component, form) is None


def test_windows_overlap_respects_declared_split_windows() -> None:
    """P1 #4: неперекрывающиеся окна project.yaml отвергают `windows_overlap`."""
    clean = _example_form()
    overlapping = _example_form()
    overlapping["split"]["windows"][0]["stop_day"] = 345

    control = {"name": "К-1", "expect": "windows_overlap"}
    assert probe_control_reachability(control, clean) is not None
    assert probe_control_reachability(control, overlapping) is None


def test_positive_class_is_adapted_for_rate_contradicts_expectation() -> None:
    """P1 #5: `positive_class=event_within_deadline` переносится в пробу N13."""
    form = _example_form()
    form["outcome"]["positive_class"] = "event_within_deadline"
    form["outcome"]["expected_positive_rate"] = 0.01
    form["outcome"]["expected_within"] = 0.15

    assert (
        probe_control_reachability({"name": "К-1", "expect": "rate_contradicts_expectation"}, form)
        is None
    )


def test_columnless_controls_respect_missing_status_and_matching_temporal() -> None:
    """P2 #6: контроль без `column` учитывает отсутствие роли `status` и `temporal` формы."""
    no_status = _example_form()
    no_status["columns"] = [c for c in no_status["columns"] if c["role"] != "status"]
    ctrl_status = {"name": "К-1", "expect": "status_timestamp_conflict"}
    assert probe_control_reachability(ctrl_status, no_status) is not None

    same_temporal = _example_form()
    same_temporal["outcome"]["comparison"] = "direct"
    for col in same_temporal["columns"]:
        if col["name"] in ("event_at", "deadline_on"):
            col["temporal"] = "instant"
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "mixed_temporal_comparison"}, same_temporal
        )
        is not None
    )


def test_missing_value_as_of_does_not_collide_with_injector_column_name() -> None:
    """P2 #7: отсутствующая в форме ссылка `deadline_fixed_at` не совпадает с колонкой стенда."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["value_as_of"] = "deadline_fixed_at"

    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "feature",
            "expect": "value_revised_after_decision",
        },
        form,
    )
    assert reason is not None


def test_full_form_without_availability_does_not_inherit_injector_availability() -> None:
    """P2 #8: в полной форме отсутствие `availability` означает `unknown`, а не `at_decision`."""
    form = _example_form()
    for col in form["columns"]:
        col.pop("availability", None)
        col.pop("source_of_claim", None)

    reason = probe_control_reachability(
        {"name": "К-1", "column": "size", "role": "feature", "expect": "feature_after_decision"},
        form,
    )
    assert reason is not None


def test_task_validation_handles_string_false_and_null_target_kind() -> None:
    """P2 #9: строковое 'false' отключает предпосылку, а `target_kind: null` даёт отказ."""
    str_false = _example_form()
    str_false["task"]["has_process"] = "false"
    ctrl_status = {"name": "К-1", "expect": "status_timestamp_conflict"}
    assert probe_control_reachability(ctrl_status, str_false) is not None

    null_kind = _example_form()
    null_kind["task"]["target_kind"] = None
    reason = probe_control_reachability(
        {"name": "К-1", "expect": "status_timestamp_conflict"}, null_kind
    )
    assert reason is not None
    assert "проба на форме невозможна" in reason


def test_direction_contradicts_domain_accepts_decreases_as_well_as_increases() -> None:
    """P2 #10: `direction: decreases` не отвергается из-за фиксированного знака генератора."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "lead_days":
            col["direction"] = "decreases"

    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "lead_days",
                "role": "feature",
                "expect": "direction_contradicts_domain",
            },
            form,
        )
        is None
    )


def test_not_applicable_skip_keeps_reason_in_diagnostics() -> None:
    """P2 #11: при `NotApplicable` (пустом `unmet`) диагностика печатает `skipped.reason`."""
    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "feature",
            "expect": "direction_contradicts_domain",
        },
        _example_form(),
    )

    assert reason is not None
    assert "не выполнены предпосылки: )" not in reason
    assert "N8 пропущена (" in reason


# --- Регрессии по 9 находкам независимого ревью DS-005 (r2) ------------------


def test_r2_p1_undeclared_temporal_kind_refused_for_regular_feature() -> None:
    """r2 P1 #1: `size` не компонент исхода — `undeclared_temporal_kind` недостижима."""
    form = _example_form()
    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "undeclared_temporal_kind",
    }
    assert probe_control_reachability(control, form) is not None


def test_r2_p1_outcome_component_as_feature_refused_for_deadline_role() -> None:
    """r2 P1 #2: при `deadline_on` с ролью `deadline` дефект `event_at` не засчитывается."""
    form = _example_form()
    control = {
        "name": "К-1",
        "column": "deadline_on",
        "role": "deadline",
        "expect": "outcome_component_as_feature",
    }
    assert probe_control_reachability(control, form) is not None


def test_r2_p1_columnless_declarative_controls_refused_on_clean_full_form() -> None:
    """r2 P1 #3: без `column` на полной форме `undeclared_availability` и `C6` отклоняются."""
    form = _example_form()
    assert (
        probe_control_reachability({"name": "К-1", "expect": "undeclared_availability"}, form)
        is not None
    )
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "outcome_component_as_feature"}, form
        )
        is not None
    )


def test_r6_p1_feature_window_overlap_refused_because_runner_purges_before_n2i() -> None:
    """r6 P1 #2: `dsx.runner.run` чистит пересекающиеся окна до N2i — проба честно отказывает."""
    form = _example_form()
    form["task"]["object_lifetime"] = "recurring"
    for col in form["columns"]:
        if col["role"] == "feature":
            col["window_lookback_days"] = 120
            col["window_source"] = "project"

    control = {
        "name": "К-1",
        "column": "lead_days",
        "role": "feature",
        "expect": "feature_window_overlap",
    }
    assert probe_control_reachability(control, form) is not None


def test_r2_p2_windows_overlap_keeps_reserve_beyond_late_overlapping_windows() -> None:
    """r2 P2 #5: единый масштаб `windows` и `reserve_from_day` сохраняет перекрытие."""
    form = _example_form()
    form["split"] = {
        "windows": [
            {"name": "w0", "start_day": 460, "stop_day": 490},
            {"name": "w1", "start_day": 480, "stop_day": 500},
        ],
        "reserve_from_day": 510,
    }

    assert probe_control_reachability({"name": "К-1", "expect": "windows_overlap"}, form) is None


def test_r2_p2_measured_at_role_column_is_preserved_in_full_form() -> None:
    """r2 P2 #6: валидная колонка `meter_at` с ролью `measured_at` не подменяется на `event_at`."""
    form = _example_form()
    form["columns"].append({"name": "meter_at", "role": "measured_at", "temporal": "instant"})
    form["columns"].append(
        {
            "name": "actual_days",
            "role": "feature",
            "availability": "after",
            "value_as_of": "decided_at",
            "measured_at": "meter_at",
            "window_lookback_days": 5,
            "window_source": "project",
            "source_of_claim": "project",
        }
    )

    control = {
        "name": "К-1",
        "column": "actual_days",
        "role": "feature",
        "expect": "feature_after_decision",
    }
    assert probe_control_reachability(control, form) is None


def test_r2_p2_window_clock_equal_to_available_at_is_refused() -> None:
    """r2 P2 #7: `window_clock` на колонке с ролью `available_at` делает S9 недостижимой."""
    form = _example_form()
    form["columns"].append({"name": "occurred_at", "role": "available_at", "temporal": "instant"})
    for col in form["columns"]:
        if col["name"] == "size":
            col["window_lookback_days"] = 30
            col["window_source"] = "project"
            col["window_clock"] = "occurred_at"

    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "window_clock_unknowable",
    }
    assert probe_control_reachability(control, form) is not None


def test_r2_p2_rate_contradicts_expectation_passes_even_near_base_rate() -> None:
    """r2 P2 #8: `expected_positive_rate=0.13 ± 0.05` (рядом с базовым миром) проходит."""
    form = _example_form()
    form["outcome"]["expected_positive_rate"] = 0.13
    form["outcome"]["expected_within"] = 0.05

    assert (
        probe_control_reachability({"name": "К-1", "expect": "rate_contradicts_expectation"}, form)
        is None
    )


@pytest.mark.parametrize(
    "expect",
    [
        "duplicate_rows",
        "event_before_decision",
        "outcome_known_at_decision",
        "sentinel_as_value",
        "status_timestamp_conflict",
        "post_treatment_missingness",
        "truncated_tail",
        "missing_period",
        "label_immaturity",
        "informative_unobservability",
        "observability_varies_over_time",
        "non_stationary_target",
        "degenerate_outcome",
        "unstable_feature_relation",
        "incomparable_support",
        "entity_overlap_across_splits",
        "undeclared_group",
        "undeclared_column",
        "unusable_training_part",
        "unusable_measured_part",
        "premise_mismatch",
        "feature_after_decision",
    ],
)
def test_r2_p2_full_example_form_passes_data_defect_findings(expect: str) -> None:
    """r2 P2 #9: сквозная проверка адаптации реальной полной формы `synthetic-delay`."""
    form = _example_form()
    assert probe_control_reachability({"name": "К-1", "expect": expect}, form) is None


# --- Регрессии по 12 находкам независимого ревью DS-005 (r3) -----------------


def test_r3_p1_s10_does_not_credit_deadline_for_foreign_feature_signal() -> None:
    """r3 P1 #1: чужой сигнал S10 по `size` не засчитывается контролю `deadline_on`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["value_as_of"] = "deadline_on"
    control = {
        "name": "К-1",
        "column": "deadline_on",
        "role": "deadline",
        "expect": "value_revised_after_decision",
    }
    assert probe_control_reachability(control, form) is not None


def test_r3_p1_undeclared_column_refused_for_already_declared_column() -> None:
    """r3 P1 #2: объявленная колонка `size` не проходит `undeclared_column` за счёт служебной."""
    form = _example_form()
    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "undeclared_column",
    }
    assert probe_control_reachability(control, form) is not None


def test_r3_p1_feature_window_mismatch_passes_with_unquoted_s7_detail() -> None:
    """r3 P1 #3: S7 печатает `size: ...` без кавычек — контроль `size` проходит."""
    form = _example_form()
    form["columns"].append({"name": "meter_at", "role": "measured_at", "temporal": "instant"})
    for col in form["columns"]:
        if col["name"] == "size":
            col["measured_at"] = "meter_at"
            col["window_lookback_days"] = 5
            col["window_source"] = "project"

    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "feature_window_mismatch",
    }
    assert probe_control_reachability(control, form) is None


def test_r3_p2_minimal_form_does_not_inherit_direction_or_window_from_stand() -> None:
    """r3 P2 #4: минимальная форма без `direction` и окна не наследует их от стенда."""
    minimal = {
        "columns": [
            {"name": "t", "role": "decision_time"},
            {
                "name": "x",
                "role": "feature",
                "availability": "at_decision",
                "source_of_claim": "паспорт",
                "value_as_of": "t",
            },
        ]
    }
    for expect in ("direction_contradicts_domain", "window_clock_unknowable"):
        ctrl = {"name": "К-1", "column": "x", "role": "feature", "expect": expect}
        assert probe_control_reachability(ctrl, minimal) is not None


def test_r3_p2_full_form_checks_registry_all_for_mechanism(monkeypatch) -> None:
    """r3 P2 #5: при пустом `protocol.probe.ALL` полная форма отказывает по шагу 2 спеки."""
    import protocol.probe as probe_mod

    monkeypatch.setattr(probe_mod, "ALL", ())
    reason = probe_control_reachability(
        {"name": "К-1", "expect": "duplicate_rows"}, _example_form()
    )
    assert reason is not None
    assert "нет механизма" in reason


def test_r3_p2_columnless_direction_finds_declared_feature_after_first() -> None:
    """r3 P2 #6: без `column` N8 находит `direction: increases` на втором признаке `size`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["direction"] = "increases"
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "direction_contradicts_domain"}, form
        )
        is None
    )


def test_r3_p2_incomparable_support_shifts_inside_early_windows() -> None:
    """r3 P2 #7: сдвиг N5 приходится на границу окон `[60,120)` и `[120,180)`."""
    form = _example_form()
    form["split"] = {
        "windows": [
            {"name": "w0", "start_day": 60, "stop_day": 120},
            {"name": "w1", "start_day": 120, "stop_day": 180},
        ],
        "reserve_from_day": 240,
    }
    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "incomparable_support",
    }
    assert probe_control_reachability(control, form) is None


def test_r3_p2_simultaneity_undeclared_uses_declared_simultaneous_kind_value() -> None:
    """r3 P2 #8: `simultaneous_kinds=not_possible` с `simultaneous_kind_value=both` ловит N12."""
    form = _example_form()
    form["columns"].append({"name": "kind", "role": "event_kind"})
    form["task"]["target_kind"] = "competing"
    form["task"]["simultaneous_kinds"] = "not_possible"
    form["task"]["simultaneous_kind_value"] = "both"
    form["outcome"]["primary_kind"] = "failure"

    assert (
        probe_control_reachability({"name": "К-1", "expect": "simultaneity_undeclared"}, form)
        is None
    )


def test_r3_p2_rate_contradicts_expectation_passes_with_wide_tolerance() -> None:
    """r3 P2 #9: при `expected_positive_rate=0.50` и `expected_within=0.495` N13 срабатывает."""
    form = _example_form()
    form["outcome"]["expected_positive_rate"] = 0.50
    form["outcome"]["expected_within"] = 0.495
    assert (
        probe_control_reachability({"name": "К-1", "expect": "rate_contradicts_expectation"}, form)
        is None
    )


def test_r3_p2_incompatible_targets_return_diagnostic_refusal_without_crash() -> None:
    """r3 P2 #10–11: `A11` на `status` и `A14` на `deadline_on` не падают с ComputeError."""
    form = _example_form()
    r1 = probe_control_reachability(
        {
            "name": "К-1",
            "column": "status",
            "role": "status",
            "expect": "post_treatment_missingness",
        },
        form,
    )
    r2 = probe_control_reachability(
        {"name": "К-2", "column": "deadline_on", "role": "deadline", "expect": "sentinel_as_value"},
        form,
    )
    assert r1 is not None
    assert r2 is not None


def test_r3_p2_temp_mask_name_never_collides_with_column_named_p() -> None:
    """r3 P2 #12: признак с именем `_p` не удаляется служебной маской при `sentinel_as_value`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["name"] = "_p"
    control = {
        "name": "К-1",
        "column": "_p",
        "role": "feature",
        "expect": "sentinel_as_value",
    }
    assert probe_control_reachability(control, form) is None


# --- Регрессии по замечаниям четвёртого независимого ревью (r4) --------------


def test_r4_p1_control_on_ignored_column_cannot_pass_via_event_at_defect() -> None:
    """r4 P1 #1: контроль по `size (ignored)` не может пройти за счёт дефекта в `event_at`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "size":
            col["role"] = "ignored"
    control = {
        "name": "К-1",
        "column": "size",
        "role": "ignored",
        "expect": "event_before_decision",
    }
    reason = probe_control_reachability(control, form)
    assert reason is not None
    assert "не участвует" in reason


def test_r4_p2_eval_window_named_like_feature_is_not_credited_as_feature_overlap() -> None:
    """r4 P2 #2: имя оценочного окна `'size'` не засчитывается как имя признака в N2i."""
    form = _example_form()
    form["task"]["object_lifetime"] = "recurring"
    for col in form["columns"]:
        if col["role"] == "feature":
            col["window"] = {"lookback_days": 120 if col["name"] == "lead_days" else 0}
    form["split"]["windows"][0]["name"] = "size"
    control = {
        "name": "К-1",
        "column": "size",
        "role": "feature",
        "expect": "feature_window_overlap",
    }
    assert probe_control_reachability(control, form) is not None


def test_r4_p2_quoted_reserve_day_preserves_declared_reserve() -> None:
    """r4 P2 #3: строковое `reserve_from_day: '425'` эквивалентно числу `425`."""
    form_int = _example_form()
    form_int["split"]["reserve_from_day"] = 425
    form_str = _example_form()
    form_str["split"]["reserve_from_day"] = "425"
    control = {"name": "К-1", "expect": "no_reserved_measurement_sample"}
    assert probe_control_reachability(control, form_int) is not None
    assert probe_control_reachability(control, form_str) is not None


def test_r4_p2_feature_after_decision_preserves_datetime_columns_and_never_crashes() -> None:
    """r4 P2 #4: `event_at` как feature(`after`) проходит; `decided_at` даёт отказ без падения."""
    form_ev = _example_form()
    for col in form_ev["columns"]:
        if col["name"] == "event_at":
            col["role"] = "feature"
            col["availability"] = "after"
            col["source_of_claim"] = "case"
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "event_at",
                "role": "feature",
                "expect": "feature_after_decision",
            },
            form_ev,
        )
        is None
    )

    form_dec = _example_form()
    reason = probe_control_reachability(
        {
            "name": "К-2",
            "column": "decided_at",
            "role": "decision_time",
            "expect": "feature_after_decision",
        },
        form_dec,
    )
    assert isinstance(reason, str)


def test_r4_p2_feature_after_decision_without_column_ignores_feature_order() -> None:
    """r4 P2 #5: контроль без `column` находит достижимый признак, даже если первый `unknown`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "lead_days":
            col["availability"] = "unknown"
    assert (
        probe_control_reachability({"name": "К-1", "expect": "feature_after_decision"}, form)
        is None
    )


def test_r4_p2_feature_window_mismatch_works_for_long_2800_day_window() -> None:
    """r4 P2 #6: на `food-inspections` (окно 2800 дн) `feature_window_mismatch` достижим."""
    food_yaml = ROOT / "projects" / "food-inspections" / "project.yaml"
    form = yaml.safe_load(food_yaml.read_text(encoding="utf-8"))
    control = {
        "name": "К-1",
        "column": "inspections_before",
        "role": "feature",
        "expect": "feature_window_mismatch",
    }
    assert probe_control_reachability(control, form) is None


def test_r4_p2_unusable_training_part_respects_late_evaluation_window_start() -> None:
    """r4 P2 #7: позднее окно `400..450` всё равно воспроизводит `unusable_training_part`."""
    form = _example_form()
    form["split"]["windows"] = [{"name": "late", "start_day": 400, "stop_day": 450}]
    assert (
        probe_control_reachability({"name": "К-1", "expect": "unusable_training_part"}, form)
        is None
    )


def test_r4_p2_minimal_form_refuses_undeclared_column_for_declared_column() -> None:
    """r4 P2 #8: минимальная форма не засчитывает `extra_measurement` за объявленную `z`."""
    minimal = {
        "columns": [
            {"name": "t", "role": "decision_time", "temporal": "instant"},
            {"name": "z", "role": "ignored"},
        ]
    }
    control = {
        "name": "К-1",
        "column": "z",
        "role": "ignored",
        "expect": "undeclared_column",
    }
    assert probe_control_reachability(control, minimal) is not None


def test_r4_p2_full_form_does_not_fabricate_missing_decision_or_event_columns() -> None:
    """r4 P2 #9: форма с `task` и только `entity_id` не достраивает фиктивные колонки."""
    form = {
        "task": _example_form()["task"],
        "columns": [{"name": "id", "role": "entity_id"}],
    }
    reason = probe_control_reachability({"name": "К-1", "expect": "event_before_decision"}, form)
    assert isinstance(reason, str)


def test_r4_p2_omitted_has_process_in_task_defaults_to_false() -> None:
    """r4 P2 #10: пропущенный `has_process` в `task` остаётся `False`, как в `TaskSpec`."""
    form = _example_form()
    del form["task"]["has_process"]
    reason = probe_control_reachability(
        {"name": "К-1", "expect": "status_timestamp_conflict"}, form
    )
    assert reason is not None
    assert "A5" in reason or "process" in reason


def test_r4_p2_schema_validation_error_returns_diagnostic_string() -> None:
    """r4 P2 #11: замена роли единственного `decision_time` даёт строку отказа, не исключение."""
    form = _example_form()
    control = {
        "name": "К-1",
        "column": "decided_at",
        "role": "feature",
        "expect": "feature_after_decision",
    }
    reason = probe_control_reachability(control, form)
    assert isinstance(reason, str)
    assert "К-1" in reason


def test_r5_sentinel_as_value_works_on_temporal_feature_column() -> None:
    """A14 проверяет любую строковую колонку схемы, включая feature с `temporal: date`."""
    form = _example_form()
    form["columns"].append(
        {
            "name": "sample_date",
            "role": "feature",
            "temporal": "date",
            "availability": "at_decision",
            "source_of_claim": "форма",
        }
    )
    control = {
        "name": "К-1",
        "column": "sample_date",
        "role": "feature",
        "expect": "sentinel_as_value",
    }
    assert probe_control_reachability(control, form) is None


def test_r5_second_status_or_group_column_is_refused_for_first_column_only_checks() -> None:
    """A5 и N14 смотрят только на `by_role(...)[0]` — вторая колонка той же роли недостижима."""
    form = _example_form()
    form["columns"].append({"name": "second_status", "role": "status"})
    form["columns"].append({"name": "grp1", "role": "group_id"})
    form["columns"].append({"name": "grp2", "role": "group_id"})

    r_status = probe_control_reachability(
        {
            "name": "К-1",
            "column": "second_status",
            "role": "status",
            "expect": "status_timestamp_conflict",
        },
        form,
    )
    r_group = probe_control_reachability(
        {
            "name": "К-2",
            "column": "grp2",
            "role": "group_id",
            "expect": "group_overlap_across_splits",
        },
        form,
    )
    assert r_status is not None
    assert r_group is not None
    # Первые колонки тех же ролей — достижимы.
    assert (
        probe_control_reachability(
            {
                "name": "К-3",
                "column": "status",
                "role": "status",
                "expect": "status_timestamp_conflict",
            },
            form,
        )
        is None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-4",
                "column": "grp1",
                "role": "group_id",
                "expect": "group_overlap_across_splits",
            },
            form,
        )
        is None
    )


# --- Регрессии по замечаниям шестого независимого ревью (r6) ----------------


def test_r6_p1_two_linked_controls_remain_valid_after_both_spent(tmp_path: Path) -> None:
    """r6 P1 #1: после снятия двух связанных контролей (size + status) проба остаётся зелёной."""
    form_planted = _example_form()
    form_path = tmp_path / "project.yaml"
    form_path.write_text(yaml.safe_dump(form_planted, allow_unicode=True), encoding="utf-8")

    prereg_text = (
        "# Пре-регистрация кейса 21\n\n"
        "```yaml\n"
        "project: проба\n"
        "controls:\n"
        "  - {name: К-1, column: size, role: feature, clean_role: ignored,\n"
        "     expect: post_treatment_missingness, basis: plant}\n"
        "  - {name: К-2, column: status, role: status, clean_role: ignored,\n"
        "     expect: status_timestamp_conflict, basis: plant}\n"
        "```\n"
    )
    prereg_path = tmp_path / "prereg-case-21.md"
    prereg_path.write_text(prereg_text, encoding="utf-8")
    assert unreachable_controls(prereg_path, form_path) == []

    # Переводим обе колонки в clean_role: ignored (снятие обоих контролей).
    form_clean = _example_form()
    for col in form_clean["columns"]:
        if col["name"] in ("size", "status"):
            col["role"] = "ignored"
    form_path.write_text(yaml.safe_dump(form_clean, allow_unicode=True), encoding="utf-8")
    assert unreachable_controls(prereg_path, form_path) == []


def test_r6_p1_entity_overlap_uses_natural_key_for_one_shot_and_entity_id_for_recurring() -> None:
    """r6 P1 #3: для `one_shot` с `natural_key` N2 проверяет `natural_key`, а не `entity_id`."""
    form = _example_form()
    form["columns"].append({"name": "patient", "role": "natural_key"})
    form["task"]["object_lifetime"] = "one_shot"

    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "patient",
                "role": "natural_key",
                "expect": "entity_overlap_across_splits",
            },
            form,
        )
        is None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-2",
                "column": "entity_id",
                "role": "entity_id",
                "expect": "entity_overlap_across_splits",
            },
            form,
        )
        is not None
    )

    form_rec = _example_form()
    form_rec["columns"].append({"name": "patient", "role": "natural_key"})
    form_rec["task"]["object_lifetime"] = "recurring"
    assert (
        probe_control_reachability(
            {
                "name": "К-3",
                "column": "entity_id",
                "role": "entity_id",
                "expect": "entity_overlap_across_splits",
            },
            form_rec,
        )
        is None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-4",
                "column": "patient",
                "role": "natural_key",
                "expect": "entity_overlap_across_splits",
            },
            form_rec,
        )
        is not None
    )


def test_r6_p2_premise_mismatch_on_status_does_not_credit_stream_discrepancy() -> None:
    """r6 P2 #4: контролю `status` не засчитывается расхождение `stream` по `decided_at`."""
    form = _example_form()
    form["task"]["has_process"] = True
    form["task"]["is_stream"] = False
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "premise_mismatch",
            },
            form,
        )
        is not None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-2",
                "column": "decided_at",
                "role": "decision_time",
                "expect": "premise_mismatch",
            },
            form,
        )
        is None
    )


def test_r6_p2_competing_kinds_refuses_event_at_and_accepts_event_kind() -> None:
    """r6 P2 #5: `competing_kinds_collapsed` проверяет `event_kind`, не `event_at`."""
    form = _example_form()
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "event_at",
                "role": "outcome_component",
                "expect": "competing_kinds_collapsed",
            },
            form,
        )
        is not None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-2",
                "column": "kind",
                "role": "event_kind",
                "expect": "competing_kinds_collapsed",
            },
            form,
        )
        is None
    )


def test_r6_p2_short_one_day_windows_densified_for_rate_contradicts_expectation() -> None:
    """r6 P2 #6: короткие однодневные окна досыпаются, и достижимый N13 проходит."""
    form = _example_form()
    form["split"]["windows"] = [
        {"name": "w0", "start_day": 296, "stop_day": 297},
        {"name": "w1", "start_day": 339, "stop_day": 340},
        {"name": "w2", "start_day": 382, "stop_day": 383},
    ]
    form["outcome"]["expected_positive_rate"] = 0.25
    form["outcome"]["expected_within"] = 0.05
    assert (
        probe_control_reachability({"name": "К-1", "expect": "rate_contradicts_expectation"}, form)
        is None
    )


def test_r6_p2_reserve_until_day_respected_for_no_reserved_measurement_sample() -> None:
    """r6 P2 #7: `reserve_until_day` передаётся в `split_by_windows` (P5 для пустого отрезка)."""
    form = _example_form()
    form["split"]["reserve_from_day"] = 515
    form["split"]["reserve_until_day"] = 516
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "no_reserved_measurement_sample"}, form
        )
        is None
    )


def test_r6_p2_closing_bracket_in_column_name_matched_in_signal_list() -> None:
    """r6 P2 #8: имя колонки `'dose [mg]'` со скобкой корректно сопоставляется в списке S10."""
    form = _example_form()
    form["columns"].append(
        {
            "name": "dose [mg]",
            "role": "feature",
            "availability": "at_decision",
            "source_of_claim": "форма",
        }
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "dose [mg]",
                "role": "feature",
                "expect": "value_revised_after_decision",
            },
            form,
        )
        is None
    )


def test_r6_p2_invalid_availability_in_minimal_form_returns_diagnostic_string() -> None:
    """r6 P2 #9: опечатка в `availability` минимальной формы даёт строку отказа, не ValueError."""
    minimal = {
        "columns": [
            {"name": "decided", "role": "decision_time", "temporal": "instant"},
            {"name": "x", "role": "feature", "availability": "typo"},
        ]
    }
    reason = probe_control_reachability(
        {"name": "К-1", "column": "x", "role": "feature", "expect": "feature_after_decision"},
        minimal,
    )
    assert isinstance(reason, str)
    assert "К-1" in reason


# --- Регрессии по замечаниям седьмого независимого ревью (r7) ---------------


def test_r7_p1_split_error_like_competing_without_event_kind_blocks_duplicate_rows() -> None:
    """r7 P1 #1: ошибка `LabelError` на построении сплита не проглатывается в пользу A3."""
    form = _example_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "failure"
    reason = probe_control_reachability({"name": "К-1", "expect": "duplicate_rows"}, form)
    assert reason is not None


def test_r7_p1_feature_window_mismatch_does_not_confuse_size_with_size_colon_mean() -> None:
    """r7 P1 #2: сигнал S7 по `size:mean` не засчитывается колонке `size` без окна."""
    form = _example_form()
    form["columns"].append({"name": "meas", "role": "measured_at", "temporal": "instant"})
    form["columns"].append(
        {
            "name": "size:mean",
            "role": "feature",
            "availability": "at_decision",
            "source_of_claim": "форма",
            "measured_at": "meas",
            "window_lookback_days": 7,
            "window_lag_days": 1,
            "window_source": "форма",
        }
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "size",
                "role": "feature",
                "expect": "feature_window_mismatch",
            },
            form,
        )
        is not None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-2",
                "column": "size:mean",
                "role": "feature",
                "expect": "feature_window_mismatch",
            },
            form,
        )
        is None
    )


def test_r7_p2_no_reserved_measurement_sample_passes_when_gap_before_reserve() -> None:
    """r7 P2 #3: при зазоре между последним окном (425) и резервом (474) P5 достижим."""
    form = _example_form()
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "no_reserved_measurement_sample"}, form
        )
        is None
    )


def test_r7_p2_post_treatment_missingness_without_column_works_when_all_features_unknown() -> None:
    """r7 P2 #4: A11 без `column` проверяет все `Role.FEATURE`, включая `availability=unknown`."""
    form = _example_form()
    for col in form["columns"]:
        if col["role"] == "feature":
            col["availability"] = "unknown"
            col.pop("source_of_claim", None)
    assert (
        probe_control_reachability({"name": "К-1", "expect": "post_treatment_missingness"}, form)
        is None
    )


def test_r7_p2_single_aborted_missing_cause_still_produces_distinct_status_pair() -> None:
    """r7 P2 #5: причина `status_value='aborted'` не ломает A11 совпадением статусов."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {
            "name": "отменено",
            "meaning": "not_occurred",
            "status_value": "aborted",
        }
    ]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "size",
                "role": "feature",
                "expect": "post_treatment_missingness",
            },
            form,
        )
        is None
    )


def test_r7_p2_undeclared_group_without_column_can_use_status_column() -> None:
    """r7 P2 #6: N14 без `column` находит группировку в колонке `status`, если признаков нет."""
    form = _example_form()
    form["columns"] = [
        c for c in form["columns"] if c["role"] not in ("feature", "ignored")
    ]
    assert (
        probe_control_reachability({"name": "К-1", "expect": "undeclared_group"}, form) is None
    )


def test_r7_p2_short_window_densified_enough_for_observation_reason_matters() -> None:
    """r7 P2 #7: короткое однодневное окно даёт >= 100 строк на каждую причину в N17."""
    form = _example_form()
    form["columns"].append({"name": "why", "role": "observation_reason"})
    form["split"]["windows"] = [{"name": "w0", "start_day": 296, "stop_day": 297}]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "why",
                "role": "observation_reason",
                "expect": "observation_reason_matters",
            },
            form,
        )
        is None
    )


def test_r7_p2_columns_only_form_is_refused_and_full_form_binds_status_control() -> None:
    """r7 P2 #8 + r13 P1 #1: неполная `columns`-форма отвергается; полная привязывает `status`."""
    minimal = {
        "columns": [
            {"name": "t", "role": "decision_time", "temporal": "instant"},
            {"name": "s", "role": "status"},
        ]
    }
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "s",
                "role": "status",
                "expect": "status_timestamp_conflict",
            },
            minimal,
        )
        is not None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "state",
                "role": "status",
                "expect": "status_timestamp_conflict",
            },
            _base_form(),
        )
        is None
    )


def test_r7_p2_minimal_form_omitted_availability_defaults_to_unknown() -> None:
    """r7 P2 #9: пропущенный `availability` в минимальной форме эквивалентен `unknown`."""
    minimal_omitted = {
        "columns": [
            {"name": "t", "role": "decision_time", "temporal": "instant"},
            {"name": "v", "role": "feature"},
        ]
    }
    minimal_explicit = {
        "columns": [
            {"name": "t", "role": "decision_time", "temporal": "instant"},
            {"name": "v", "role": "feature", "availability": "unknown"},
        ]
    }
    ctrl = {
        "name": "К-1",
        "column": "v",
        "role": "feature",
        "expect": "feature_after_decision",
    }
    assert probe_control_reachability(ctrl, minimal_omitted) is not None
    assert probe_control_reachability(ctrl, minimal_explicit) is not None


# --- Регрессии по замечаниям восьмого независимого ревью (r8) ---------------


def test_r8_p1_outcome_contract_error_before_run_checks_refuses_a10_controls() -> None:
    """r8 P1 #1: при `OutcomeContractError` до `run_checks` `dsx.runner.run` не даёт отчёт."""
    form_direct = _example_form()
    form_direct["outcome"]["comparison"] = "direct"
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "mixed_temporal_comparison"}, form_direct
        )
        is not None
    )

    form_no_temporal = _example_form()
    for col in form_no_temporal["columns"]:
        if col["name"] == "event_at":
            col["temporal"] = None
    assert (
        probe_control_reachability(
            {"name": "К-2", "expect": "undeclared_temporal_kind"}, form_no_temporal
        )
        is not None
    )


def test_r8_p1_duplicate_rows_cannot_be_bound_to_single_column() -> None:
    """r8 P1 #2: табличный A3 (`duplicate_rows`) не может быть привязан к одной колонке `size`."""
    form = _example_form()
    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "feature",
            "expect": "duplicate_rows",
        },
        form,
    )
    assert reason is not None
    assert probe_control_reachability({"name": "К-2", "expect": "duplicate_rows"}, form) is None


def test_r8_p2_malformed_split_window_key_is_refused_without_fallback() -> None:
    """r8 P2 #3: опечатка `start_days` в `split.windows` даёт отказ без запасного разбиения."""
    form = _example_form()
    form["split"]["windows"][0]["start_days"] = form["split"]["windows"][0].pop("start_day")
    reason = probe_control_reachability({"name": "К-1", "expect": "duplicate_rows"}, form)
    assert reason is not None


def test_r8_p2_bounded_reserve_starting_at_last_window_stop_still_reaches_p5() -> None:
    """r8 P2 #4: резерв `[425, 474)` при конце последнего окна 425 достигает P5."""
    form = _example_form()
    form["split"]["reserve_from_day"] = 425
    form["split"]["reserve_until_day"] = 474
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "no_reserved_measurement_sample"}, form
        )
        is None
    )


def test_r8_p2_informative_unobservability_without_column_works_without_features() -> None:
    """r8 P2 #5: N16 без `column` достижима и в схеме вообще без колонок роли `feature`."""
    form = _example_form()
    form["columns"] = [c for c in form["columns"] if c["role"] != "feature"]
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "informative_unobservability"}, form
        )
        is None
    )


def test_r8_p2_competing_second_kind_never_collides_with_primary_kind_other() -> None:
    """r8 P2 #6: при `primary_kind='kind_other'` синтезируется отличный второй вид для N12."""
    form = _example_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "kind_other"
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability({"name": "К-1", "expect": "simultaneity_undeclared"}, form)
        is None
    )


def test_r8_p2_empty_form_refuses_unknown_control_column() -> None:
    """r8 P2 #7: на пустой форме `{}` указанная несуществующая колонка `ghost` отвергается."""
    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "ghost",
            "role": "ignored",
            "expect": "feature_after_decision",
        },
        {},
    )
    assert reason is not None
    assert "ghost" in reason


# --- Регрессии по замечаниям девятого независимого ревью (r9) ---------------


def test_r9_p1_entity_id_as_ignored_refused_because_runner_fails_sample_registration() -> None:
    """r9 P1 #1: перевод единственного `entity_id` в `ignored` валит `dsx.runner.run`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "entity_id":
            col["role"] = "ignored"
    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "entity_id",
            "role": "ignored",
            "clean_role": "entity_id",
            "expect": "sentinel_as_value",
        },
        form,
    )
    assert reason is not None


def test_r9_p1_invalid_project_forms_rejected_by_project_form_loader() -> None:
    """r9 P1 #2: формы без `reserve_from_day` или `primary_kind` (competing) отвергаются."""
    form_no_reserve = _example_form()
    del form_no_reserve["split"]["reserve_from_day"]
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "no_reserved_measurement_sample"}, form_no_reserve
        )
        is not None
    )

    form_no_primary = _example_form()
    form_no_primary["task"]["target_kind"] = "competing"
    form_no_primary["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability({"name": "К-2", "expect": "duplicate_rows"}, form_no_primary)
        is not None
    )


def test_r9_p2_missing_cause_without_status_value_uses_null_status_for_a5() -> None:
    """r9 P2 #3: причина без `status_value` не выдумывает `'completed'` — A5 проходит на NULL."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {"name": "не наступило", "meaning": "not_occurred", "assumption": "допущение"}
    ]
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "status_timestamp_conflict"}, form
        )
        is None
    )


def test_r9_p2_label_immaturity_works_for_early_windows_10_to_30() -> None:
    """r9 P2 #4: ранние окна `[10, 30)` и резерв `[30, 60)` достигают `label_immaturity`."""
    form = _example_form()
    form["split"] = {
        "windows": [{"name": "w0", "start_day": 10, "stop_day": 30}],
        "reserve_from_day": 30,
        "reserve_until_day": 60,
    }
    assert (
        probe_control_reachability({"name": "К-1", "expect": "label_immaturity"}, form) is None
    )


def test_r9_p2_incomparable_support_handles_two_windows_with_same_start_day() -> None:
    """r9 P2 #5: два окна с `start_day=100` не мешают сдвигу третьего окна `[300, 340)`."""
    form = _example_form()
    form["split"]["windows"] = [
        {"name": "w0", "start_day": 100, "stop_day": 130},
        {"name": "w1", "start_day": 100, "stop_day": 140},
        {"name": "w2", "start_day": 300, "stop_day": 340},
    ]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "size",
                "role": "feature",
                "expect": "incomparable_support",
            },
            form,
        )
        is None
    )


def test_r9_p2_simultaneity_undeclared_handles_primary_kind_equal_to_simultaneous_value() -> None:
    """r9 P2 #6: `primary_kind == simultaneous_kind_value == 'joint'` всё равно даёт 2 вида."""
    form = _example_form()
    form["task"]["target_kind"] = "competing"
    form["task"]["simultaneous_kinds"] = "not_possible"
    form["task"]["simultaneous_kind_value"] = "joint"
    form["outcome"]["primary_kind"] = "joint"
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability({"name": "К-1", "expect": "simultaneity_undeclared"}, form)
        is None
    )


# --- Регрессии по замечаниям десятого независимого ревью (r10) --------------


def test_r10_p1_partial_split_section_stops_guarded_before_builder(tmp_path: Path) -> None:
    """r10 P1 #1: неполный `project.yaml` с `split: {reserve_from_day: 474}` блокирует `guarded`."""
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, expect: duplicate_rows, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, "split:\n  reserve_from_day: 474\n", controls)
    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder):
        guarded(project, prereg, build)
    assert calls == 0


def test_r10_p2_timezone_aware_observed_until_does_not_crash_probe() -> None:
    """r10 P2 #2: `observed_until` с часовым поясом (`Z`) проходит без `TypeError`."""
    form = _example_form()
    form["observed_until"] = "2025-08-31T00:00:00Z"
    form["outcome"]["comparison"] = "direct"
    for col in form["columns"]:
        if col["name"] == "deadline_on":
            col["temporal"] = "instant"
    form["outcome"]["missing_causes"] = [
        {"name": "неизвестно", "meaning": "unobserved", "status_value": "pending"}
    ]
    assert probe_control_reachability({"name": "К-1", "expect": "duplicate_rows"}, form) is None


def test_r10_p2_status_column_participates_in_label_immaturity() -> None:
    """r10 P2 #3: колонка `status` участвует в `label_immaturity` (A12)."""
    form = _example_form()
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "label_immaturity",
            },
            form,
        )
        is None
    )


def test_r10_p2_excluded_status_value_not_used_as_default_status_for_label_immaturity() -> None:
    """r10 P2 #4: при `not_occurred` без `status_value` и `excluded='cancelled'` A12 достижима."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {"name": "не наступило", "meaning": "not_occurred", "assumption": "допущение"},
        {"name": "отменено", "meaning": "excluded", "status_value": "cancelled"},
    ]
    assert (
        probe_control_reachability({"name": "К-1", "expect": "label_immaturity"}, form) is None
    )


def test_r10_p2_auxiliary_outcome_component_column_allows_sentinel_as_value() -> None:
    """r10 P2 #5: дополнительная колонка `cancel_reason (outcome_component)` достигает A14."""
    form = _example_form()
    form["columns"].append({"name": "cancel_reason", "role": "outcome_component"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "cancel_reason",
                "role": "outcome_component",
                "expect": "sentinel_as_value",
            },
            form,
        )
        is None
    )


# --- Регрессии по замечаниям одиннадцатого независимого ревью (r11) --------


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "task: null\n",
        "split: []\n",
        "observed_until: 2026-01-01\n",
    ],
)
def test_r11_p1_incomplete_project_yaml_stops_guarded_before_builder(
    tmp_path: Path, bad_yaml: str
) -> None:
    """r11 P1 #1: `task: null`, `split: []` и одинокий `observed_until` блокируют `guarded`."""
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, expect: duplicate_rows, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, bad_yaml, controls)
    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder):
        guarded(project, prereg, build)
    assert calls == 0


def test_r11_p2_windows_overlap_cannot_be_bound_to_decision_time_column() -> None:
    """r11 P2 #2: P10 (`windows_overlap`) зависит только от `split`, не от `decided_at`."""
    form = _example_form()
    form["split"]["windows"][1]["start_day"] = 330
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "decided_at",
                "role": "decision_time",
                "expect": "windows_overlap",
            },
            form,
        )
        is not None
    )
    assert (
        probe_control_reachability({"name": "К-2", "expect": "windows_overlap"}, form) is None
    )


def test_r11_p2_unobserved_status_with_null_not_occurred_still_reaches_label_immaturity() -> None:
    """r11 P2 #3: при `unobserved='pending'` и `not_occurred` без статуса A12 достижима."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {"name": "неизвестно", "meaning": "unobserved", "status_value": "pending"},
        {"name": "не наступило", "meaning": "not_occurred", "assumption": "допущение"},
    ]
    assert (
        probe_control_reachability({"name": "К-1", "expect": "label_immaturity"}, form) is None
    )


def test_r11_p2_deadline_column_participates_in_observability_varies_over_time() -> None:
    """r11 P2 #4: `deadline_on` участвует в отборе зрелых строк N18."""
    form = _example_form()
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "deadline_on",
                "role": "deadline",
                "expect": "observability_varies_over_time",
            },
            form,
        )
        is None
    )


def test_r11_p2_nontemporal_outcome_component_supports_undeclared_group() -> None:
    """r11 P2 #5: `cancel_reason (outcome_component)` без temporal достигает N14 с и без column."""
    form = _example_form()
    form["task"]["has_process"] = False
    form["columns"] = [
        c
        for c in form["columns"]
        if c["name"] in ("entity_id", "decided_at", "event_at", "deadline_on")
    ]
    form["columns"].append({"name": "cancel_reason", "role": "outcome_component"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "cancel_reason",
                "role": "outcome_component",
                "expect": "undeclared_group",
            },
            form,
        )
        is None
    )
    assert (
        probe_control_reachability({"name": "К-2", "expect": "undeclared_group"}, form) is None
    )


def test_r11_p2_unreferenced_measured_at_supports_sentinel_as_value() -> None:
    """r11 P2 #6: нессылочная `recorded_at (measured_at)` достигает A14."""
    form = _example_form()
    form["columns"].append(
        {"name": "recorded_at", "role": "measured_at", "temporal": "instant"}
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "recorded_at",
                "role": "measured_at",
                "expect": "sentinel_as_value",
            },
            form,
        )
        is None
    )


def test_r11_p2_early_window_1_to_2_still_reaches_entity_overlap_across_splits() -> None:
    """r11 P2 #7: раннее окно `[1, 2)` с `reserve_from_day=3` достигает N2."""
    form = _example_form()
    form["split"] = {
        "windows": [{"name": "w0", "start_day": 1, "stop_day": 2}],
        "reserve_from_day": 3,
    }
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "entity_id",
                "role": "entity_id",
                "expect": "entity_overlap_across_splits",
            },
            form,
        )
        is None
    )


# --- Регрессии по замечаниям двенадцатого независимого ревью (r12) ---------


def test_r12_p1_legacy_split_and_observed_until_without_project_form_stops_guarded(
    tmp_path: Path,
) -> None:
    """r12 P1 #1: невалидный `project.yaml` с `observed_until` и `split: {kind, column}` падает."""
    bad_yaml = (
        "observed_until: 2026-01-01\n"
        "split:\n"
        "  kind: time\n"
        "  column: t\n"
        "columns:\n"
        "  - {name: id, role: entity_id}\n"
        "  - {name: t, role: decision_time}\n"
        "  - {name: s, role: status}\n"
    )
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, expect: duplicate_rows, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, bad_yaml, controls)
    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder):
        guarded(project, prereg, build)
    assert calls == 0


def test_r12_p2_n16_type_error_returns_diagnostic_string_instead_of_raising() -> None:
    """r12 P2 #2: `TypeError` из `dsx/checks/drift.py` возвращается строкой отказа, не падает."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "event_at":
            col["role"] = "feature"
            col["availability"] = "at_decision"
            col["source_of_claim"] = "control"
    reason = probe_control_reachability(
        {
            "name": "К-1",
            "column": "size",
            "role": "feature",
            "expect": "informative_unobservability",
        },
        form,
    )
    assert isinstance(reason, str)


def test_r12_p2_feature_after_decision_detects_leak_in_date_feature() -> None:
    """r12 P2 #3: утечка через признак `billing_day` с `temporal: date` достигает N6."""
    form = _example_form()
    form["columns"].append(
        {
            "name": "billing_day",
            "role": "feature",
            "temporal": "date",
            "availability": "at_decision",
            "source_of_claim": "форма",
        }
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "billing_day",
                "role": "feature",
                "expect": "feature_after_decision",
            },
            form,
        )
        is None
    )


def test_r12_p2_window_clock_does_not_block_sentinel_in_unreferenced_measured_at() -> None:
    """r12 P2 #4: `window_clock` с `available_at` не мешает A14 на независимой `measured_at`."""
    form = _example_form()
    for col in form["columns"]:
        if col["name"] == "lead_days":
            col["window_lookback_days"] = 7
            col["window_clock"] = "decided_at"
            col["window_source"] = "форма"
    form["columns"].append(
        {"name": "ingested_at", "role": "available_at", "temporal": "instant"}
    )
    form["columns"].append(
        {"name": "recorded_at", "role": "measured_at", "temporal": "instant"}
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "recorded_at",
                "role": "measured_at",
                "expect": "sentinel_as_value",
            },
            form,
        )
        is None
    )


def test_r12_p2_undeclared_group_on_event_kind_preserves_competing_primary_kind() -> None:
    """r12 P2 #5: `undeclared_group` по `event_kind` сохраняет `primary_kind='failure'`."""
    form = _example_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "failure"
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "kind",
                "role": "event_kind",
                "expect": "undeclared_group",
            },
            form,
        )
        is None
    )


# --- Регрессии по замечаниям тринадцатого независимого ревью (r13) -----------


def test_r13_p1_columns_only_project_yaml_stops_guarded_before_builder(tmp_path: Path) -> None:
    """r13 P1 #1: `project.yaml` с одними `columns` не допускает вызова построителя в `guarded`."""
    partial_form = (
        "columns:\n"
        "  - {name: id, role: entity_id}\n"
        "  - {name: t, role: decision_time}\n"
        "  - {name: s, role: status}\n"
    )
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, expect: duplicate_rows, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, partial_form, controls)
    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder) as refusal:
        guarded(project, prereg, build)

    assert calls == 0
    assert "недостижимой" in str(refusal.value)


def test_r13_p1_degenerate_outcome_without_threshold_refuses_event_at_control() -> None:
    """r13 P1 #2: без `degenerate_beyond` контроль на `event_at`/`deadline_on` не засчитывается."""
    form_no_threshold = _example_form()
    form_no_threshold["outcome"].pop("degenerate_beyond", None)

    for col_name, role in (("event_at", "outcome_component"), ("deadline_on", "deadline")):
        assert (
            probe_control_reachability(
                {
                    "name": "К-1",
                    "column": col_name,
                    "role": role,
                    "expect": "degenerate_outcome",
                },
                form_no_threshold,
            )
            is not None
        )

    # При объявленном пороге и для бесклассового (form-level) контроля — достижимо.
    assert (
        probe_control_reachability(
            {"name": "К-1", "expect": "degenerate_outcome"},
            form_no_threshold,
        )
        is None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "event_at",
                "role": "outcome_component",
                "expect": "degenerate_outcome",
            },
            _example_form(),
        )
        is None
    )


@pytest.mark.parametrize(
    "expect",
    ["unusable_training_part", "unusable_measured_part"],
)
@pytest.mark.parametrize(
    ("col_name", "role"),
    [
        ("event_at", "outcome_component"),
        ("deadline_on", "deadline"),
        ("decided_at", "decision_time"),
    ],
)
def test_r13_p2_unusable_parts_reachable_on_event_at_and_deadline_columns(
    expect: str, col_name: str, role: str
) -> None:
    """r13 P2 #3: P8 и P9 достижимы при дефекте в `event_at`, `deadline_on` и `decided_at`."""
    assert (
        probe_control_reachability(
            {"name": "К-1", "column": col_name, "role": role, "expect": expect},
            _example_form(),
        )
        is None
    )


def test_r13_p2_feature_after_decision_detects_date_feature_referenced_by_value_as_of() -> None:
    """r13 P2 #4: ссылка `size.value_as_of: billing_day` не мешает N6 на `billing_day`."""
    form = _example_form()
    form["columns"].append(
        {
            "name": "billing_day",
            "role": "feature",
            "temporal": "date",
            "availability": "at_decision",
            "source_of_claim": "форма",
        }
    )
    for col in form["columns"]:
        if col["name"] == "size":
            col["value_as_of"] = "billing_day"

    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "billing_day",
                "role": "feature",
                "expect": "feature_after_decision",
            },
            form,
        )
        is None
    )


def test_r13_p2_informative_unobservability_detects_date_feature() -> None:
    """r13 P2 #5: `informative_unobservability` (N16) на признаке `billing_day` типа `date`."""
    form = _example_form()
    form["columns"].append(
        {
            "name": "billing_day",
            "role": "feature",
            "temporal": "date",
            "availability": "at_decision",
            "source_of_claim": "форма",
        }
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "billing_day",
                "role": "feature",
                "expect": "informative_unobservability",
            },
            form,
        )
        is None
    )


# --- Регрессии по замечаниям четырнадцатого независимого ревью (r14) --------


def test_r14_p1_empty_controls_and_invalid_project_yaml_refused_by_guarded_and_audit(
    tmp_path: Path,
) -> None:
    """r14 P1 #1a: даже при `controls: []` невалидный `project.yaml` стопорит `guarded` и аудит."""
    from protocol.preflight import audit_case_artifacts

    docs = tmp_path / "docs"
    projects = tmp_path / "projects"
    docs.mkdir()
    projects.mkdir()
    (docs / "stopping-rule.md").write_text("", encoding="utf-8")

    project = projects / "проба"
    project.mkdir()
    (project / "project.yaml").write_text("columns: []\n", encoding="utf-8")
    (project / "manifest.yaml").write_text("files: []\n", encoding="utf-8")
    (project / SEALED).write_text("", encoding="utf-8")
    (project / EMPTY_BIT).write_text("0\n", encoding="utf-8")
    prereg = docs / f"prereg-case-{FROM_CASE}.md"
    prereg.write_text(
        f"manifest: {_fingerprint(project / 'manifest.yaml')}\n"
        f"form: {_fingerprint(project / 'project.yaml')}\n"
        "```yaml\nproject: проба\ncontrols: []\n```\n"
        "```yaml\nproject: проба\nanalogs:\n  date: 2026-12-01\n  queries:\n"
        "    github: ['q']\n    kaggle: ['q']\n    openml: ['q']\n"
        "  found: []\n  taken: []\n  rejected: []\n  pitfalls: []\n```\n"
        "```yaml\nproject: проба\nchallenger:\n  none: 'тест'\n```\n",
        encoding="utf-8",
    )

    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder):
        guarded(project, prereg, build)
    assert calls == 0
    assert audit_case_artifacts(docs, projects)


def test_r14_p1_spent_control_with_invalid_actual_form_refused_by_guarded(tmp_path: Path) -> None:
    """r14 P1 #1b: снятый контроль `ignored` с оставшимся `direction` стопорит `guarded`."""
    form_dict = _base_form()
    for col in form_dict["columns"]:
        if col["name"] == "amount":
            col["role"] = "ignored"
            col["direction"] = "increases"
    form_text = yaml.safe_dump(form_dict, allow_unicode=True, sort_keys=False)
    controls_spent = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, column: amount, role: feature, clean_role: ignored,\n"
        "     expect: direction_contradicts_domain, basis: plant}\n"
        "spent_controls:\n"
        "  - {name: К-1, fired: true, outcome: 'снят'}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, form_text, controls_spent)
    from protocol.preflight import _control_roles, _form_identity

    (project / "report").mkdir()
    (project / "report" / CONTROL_RUN).write_text(
        f"case: {FROM_CASE}\n"
        "findings: [direction_contradicts_domain]\n"
        f"form: {_form_identity(project / 'project.yaml', _control_roles(prereg))}\n"
        f"manifest: {_fingerprint(project / 'manifest.yaml')}\n",
        encoding="utf-8",
    )

    calls = 0

    def build() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(OutOfOrder):
        guarded(project, prereg, build)
    assert calls == 0


def test_r14_p1_label_immaturity_on_status_requires_status_meaning() -> None:
    """r14 P1 #2: без `status_value` для `not_occurred` контроль `status` на A12 отвергается."""
    form_no_status_meaning = _example_form()
    form_no_status_meaning["outcome"]["missing_causes"] = [
        {
            "name": "не случилось",
            "meaning": "not_occurred",
            "assumption": "отсутствие без статуса",
        }
    ]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "label_immaturity",
            },
            form_no_status_meaning,
        )
        is not None
    )

    # При наличии `status_value` с развилкой `not_occurred` vs `excluded` — достижимо.
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "label_immaturity",
            },
            _example_form(),
        )
        is None
    )


def test_r14_p2_observation_reason_matters_with_competing_event_kind() -> None:
    """r14 P2 #3: `observation_reason` и `event_kind` ортогональны — N17 работает при competing."""
    form = _compatible_form_for(Finding.OBSERVATION_REASON_MATTERS)
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "failure"
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "reason",
                "role": "observation_reason",
                "expect": "observation_reason_matters",
            },
            form,
        )
        is None
    )


def test_r14_p2_window_clock_and_value_as_of_columns_reachable_for_s9_and_s10() -> None:
    """r14 P2 #4: S9 достижима на колонке часов окна `clock_col`, а S10 — на `value_as_of`."""
    form_s9 = _compatible_form_for(Finding.WINDOW_CLOCK_UNKNOWABLE)
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "clock_col",
                "role": "ignored",
                "expect": "window_clock_unknowable",
            },
            form_s9,
        )
        is None
    )

    form_s10 = _base_form()
    form_s10["columns"].append({"name": "fixed_at", "role": "ignored", "temporal": "instant"})
    for col in form_s10["columns"]:
        if col["name"] == "amount":
            col["value_as_of"] = "fixed_at"
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "fixed_at",
                "role": "ignored",
                "expect": "value_revised_after_decision",
            },
            form_s10,
        )
        is None
    )


# --- Регрессии по замечаниям пятнадцатого независимого ревью (r15) ----------


@pytest.mark.parametrize(
    ("expect", "col_name", "role"),
    [
        ("observability_varies_over_time", "deadline_on", "deadline"),
        ("observability_varies_over_time", "decided_at", "decision_time"),
        ("observability_varies_over_time", "event_at", "outcome_component"),
        ("degenerate_outcome", "deadline_on", "deadline"),
        ("rate_contradicts_expectation", "deadline_on", "deadline"),
        ("non_stationary_target", "deadline_on", "deadline"),
        ("non_stationary_target", "decided_at", "decision_time"),
        ("status_timestamp_conflict", "status", "status"),
        ("label_immaturity", "event_at", "outcome_component"),
        ("label_immaturity", "deadline_on", "deadline"),
        ("label_immaturity", "status", "status"),
    ],
)
def test_r15_p1_column_control_mutates_only_target_column(
    expect: str, col_name: str, role: str
) -> None:
    """r15 P1 #1: при контроле по колонке дефект вносится строго в целевую колонку `ctrl_col`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    form = _example_form()
    if expect == "rate_contradicts_expectation":
        form["outcome"]["expected_positive_rate"] = 0.25
        form["outcome"]["expected_within"] = 0.05
    ctrl = {"name": "К-1", "column": col_name, "role": role, "expect": expect}
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()
    expected = Finding(expect)

    base = _synthesize_frame(pf, schema, outcome, task, expected, col_name)
    candidates = _inject_data_defect(base, pf, schema, outcome, task, expected, col_name)
    assert candidates
    for cand, _ in candidates:
        changed = [c for c in base.columns if not base[c].equals(cand[c])]
        assert changed == [col_name], f"expected only {[col_name]}, changed={changed}"

    assert probe_control_reachability(ctrl, form) is None


def test_r15_p2_label_immaturity_on_status_with_fallback_not_occurred() -> None:
    """r15 P2 #2: `pending -> unobserved` + fallback `not_occurred` делает A12 достижимой."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {"name": "в ожидании", "status_value": "pending", "meaning": "unobserved"},
        {
            "name": "не случилось",
            "meaning": "not_occurred",
            "assumption": "отсутствие без статуса",
        },
    ]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "label_immaturity",
            },
            form,
        )
        is None
    )


@pytest.mark.parametrize("expect", ["unusable_training_part", "unusable_measured_part"])
def test_r15_p2_unusable_parts_reachable_on_status_column(expect: str) -> None:
    """r15 P2 #3: P8 и P9 достижимы при мутации одной колонки `status` (`completed` → `aborted`)."""
    form = _example_form()
    assert (
        probe_control_reachability(
            {"name": "К-1", "column": "status", "role": "status", "expect": expect},
            form,
        )
        is None
    )

    # Без переключаемой пары статусов — честный отказ.
    form_no_status = _example_form()
    form_no_status["outcome"]["missing_causes"] = [
        {"name": "не случилось", "meaning": "not_occurred", "assumption": "без статуса"}
    ]
    assert (
        probe_control_reachability(
            {"name": "К-1", "column": "status", "role": "status", "expect": expect},
            form_no_status,
        )
        is not None
    )


def test_r15_p2_max_observed_until_does_not_overflow_probe() -> None:
    """r15 P2 #4: `observed_until=9999-12-31T00:00:00` не роняет пробу `OverflowError`."""
    form = _example_form()
    form["observed_until"] = "9999-12-31T00:00:00"
    assert (
        probe_control_reachability({"name": "К-1", "expect": "duplicate_rows"}, form)
        is None
    )


# --- Регрессии по замечаниям шестнадцатого независимого ревью (r16) ---------


@pytest.mark.parametrize(
    ("expect", "col_name", "role"),
    [
        ("post_treatment_missingness", "region", "feature"),
        ("informative_unobservability", "region", "feature"),
        ("undeclared_group", "region", "ignored"),
        ("surrogate_key_as_entity", "entity_id", "entity_id"),
    ],
)
def test_r16_p1_base_with_single_mutated_ctrl_col_triggers_finding(
    expect: str, col_name: str, role: str
) -> None:
    """r16 P1 #1: `base.with_columns(candidate[ctrl_col])` сам порождает сигнал в `runner.run`."""
    from protocol.probe import (
        _COLUMN_SCOPED_FINDINGS,
        _build_project_form,
        _inject_data_defect,
        _signal_matches_column,
        _synthesize_frame,
    )

    from dsx import runner

    form = _example_form()
    if expect == "surrogate_key_as_entity":
        form["columns"].append({"name": "nk", "role": "natural_key"})
    ctrl = {"name": "К-1", "column": col_name, "role": role, "expect": expect}
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()
    expected = Finding(expect)

    base = _synthesize_frame(pf, schema, outcome, task, expected, col_name)
    candidates = _inject_data_defect(base, pf, schema, outcome, task, expected, col_name)
    assert candidates
    cand = candidates[0][0]
    changed = [c for c in base.columns if not base[c].equals(cand[c])]
    assert changed == [col_name], f"expected only {[col_name]}, changed={changed}"

    def _matching_count(frame) -> int:
        res = runner.run(pf, frame)
        return sum(
            1
            for s in res.checks.signals
            if s.finding is expected
            and (
                expected not in _COLUMN_SCOPED_FINDINGS
                or _signal_matches_column(expected, col_name, s.detail, schema=schema)
            )
        )

    assert _matching_count(base) == 0
    assert _matching_count(cand) >= 1
    assert _matching_count(base.with_columns(cand[col_name])) >= 1
    assert probe_control_reachability(ctrl, form) is None


def test_r16_p2_status_timestamp_conflict_works_with_single_declared_status() -> None:
    """r16 P2 #2: при одном объявленном статусе `completed` A5 на `status` достижима."""
    form = _example_form()
    form["outcome"]["missing_causes"] = [
        {"name": "завершён", "status_value": "completed", "meaning": "not_occurred"}
    ]
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "status",
                "role": "status",
                "expect": "status_timestamp_conflict",
            },
            form,
        )
        is None
    )


@pytest.mark.parametrize(
    "expect",
    [
        "degenerate_outcome",
        "rate_contradicts_expectation",
        "non_stationary_target",
        "observation_reason_matters",
    ],
)
def test_r16_p2_status_participates_in_label_based_checks(expect: str) -> None:
    """r16 P2 #3: `status` участвует в `degenerate_outcome` (и соседних проверках по метке)."""
    form = _example_form()
    if expect == "rate_contradicts_expectation":
        form["outcome"]["expected_positive_rate"] = 0.25
        form["outcome"]["expected_within"] = 0.05
    if expect == "observation_reason_matters":
        form["columns"].append({"name": "reason", "role": "observation_reason"})
    assert (
        probe_control_reachability(
            {"name": "К-1", "column": "status", "role": "status", "expect": expect},
            form,
        )
        is None
    )


def test_r16_p2_audit_catches_non_dict_entry_in_controls_list(tmp_path: Path) -> None:
    """r16 P2 #4: `controls: [K-1]` (не отображение) не пропускается молча аудитом."""
    from protocol.preflight import audit_case_artifacts

    docs = tmp_path / "docs"
    projects = tmp_path / "projects"
    docs.mkdir()
    projects.mkdir()
    (docs / "stopping-rule.md").write_text("", encoding="utf-8")

    project = projects / "проба"
    project.mkdir()
    (project / "project.yaml").write_text(
        yaml.safe_dump(_example_form(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    prereg = docs / f"prereg-case-{FROM_CASE}.md"
    prereg.write_text(
        "```yaml\nproject: проба\ncontrols: [K-1]\n```\n",
        encoding="utf-8",
    )
    problems = audit_case_artifacts(docs, projects)
    assert any("controls[0]" in p for p in problems)


# --- Регрессия из прерванного прогона r17: competing `event_kind` -----------


@pytest.mark.parametrize(
    "expect",
    [
        "degenerate_outcome",
        "rate_contradicts_expectation",
        "non_stationary_target",
        "observation_reason_matters",
        "unusable_training_part",
        "unusable_measured_part",
    ],
)
def test_r17_competing_event_kind_mutates_only_kind_and_triggers_label_checks(
    expect: str,
) -> None:
    """При `target_kind: competing` (`primary_kind`) мутация только `event_kind` достигает цели."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    form = _example_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "main"
    form["columns"].append({"name": "kind", "role": "event_kind"})
    if expect == "rate_contradicts_expectation":
        form["outcome"]["expected_positive_rate"] = 0.25
        form["outcome"]["expected_within"] = 0.05
    if expect == "observation_reason_matters":
        form["columns"].append({"name": "reason", "role": "observation_reason"})

    ctrl = {"name": "К-1", "column": "kind", "role": "event_kind", "expect": expect}
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()
    expected = Finding(expect)

    base = _synthesize_frame(pf, schema, outcome, task, expected, "kind")
    candidates = _inject_data_defect(base, pf, schema, outcome, task, expected, "kind")
    assert candidates
    changed = [c for c in base.columns if not base[c].equals(candidates[0][0][c])]
    assert changed == ["kind"]
    assert probe_control_reachability(ctrl, form) is None

    # Без `primary_kind` (`binary`) колонка `event_kind` не цензурирует метку — отказ.
    form_bin = _example_form()
    form_bin["columns"].append({"name": "kind", "role": "event_kind"})
    assert probe_control_reachability(ctrl, form_bin) is not None


# --- Регрессии по замечаниям восемнадцатого независимого ревью (r18) --------


@pytest.mark.parametrize(
    "expect",
    [
        "unusable_measured_part",
        "unusable_training_part",
        "missing_period",
        "truncated_tail",
        "no_reserved_measurement_sample",
    ],
)
def test_r18_p1_decision_time_controls_preserve_row_count_and_mutate_only_decision_col(
    expect: str,
) -> None:
    """r18 P1 #2: проверки по `decision_time` не удаляют строки, а меняют только `received_at`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    form = _base_form()
    ctrl = {
        "name": "К-1",
        "column": "received_at",
        "role": "decision_time",
        "expect": expect,
    }
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()
    expected = Finding(expect)

    base = _synthesize_frame(pf, schema, outcome, task, expected, "received_at")
    candidates = _inject_data_defect(base, pf, schema, outcome, task, expected, "received_at")
    mutated = [c for c, _ in candidates if c.height != base.height or not c.equals(base)]
    assert mutated
    for cand in mutated:
        assert cand.height == base.height
        changed = [col for col in base.columns if not base[col].equals(cand[col])]
        assert changed == ["received_at"]
    assert probe_control_reachability(ctrl, form) is None


@pytest.mark.parametrize("rate", [0.75, 0.25])
@pytest.mark.parametrize("positive_class", ["event_after_deadline", "event_within_deadline"])
def test_r18_p2_rate_contradicts_expectation_on_event_kind_with_wide_tolerance(
    rate: float, positive_class: str
) -> None:
    """r18 P2 #3: N13 на `event_kind` и `status` работает при широком `expected_within: 0.30`."""
    form = _base_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "main"
    form["outcome"]["positive_class"] = positive_class
    form["outcome"]["expected_positive_rate"] = rate
    form["outcome"]["expected_within"] = 0.30
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "kind",
                "role": "event_kind",
                "expect": "rate_contradicts_expectation",
            },
            form,
        )
        is None
    )
    assert (
        probe_control_reachability(
            {
                "name": "К-2",
                "column": "state",
                "role": "status",
                "expect": "rate_contradicts_expectation",
            },
            form,
        )
        is None
    )


@pytest.mark.parametrize("bad_col", [0, "", "   ", False, 123])
def test_r18_p2_numeric_or_blank_column_name_is_refused(bad_col: object, tmp_path: Path) -> None:
    """r18 P2 #4: `column: 0` (или пустое/нестроковое имя) отвергается, не становясь табличным."""
    ctrl = {"name": "К", "column": bad_col, "role": "feature", "expect": "duplicate_rows"}
    assert probe_control_reachability(ctrl, _base_form()) is not None

    if bad_col == 0:
        controls = (
            "```yaml\nproject: проба\ncontrols:\n"
            "  - {name: К, column: 0, role: feature, clean_role: ignored,\n"
            "     expect: duplicate_rows, basis: plant}\n"
            "```\n"
        )
        form_text = yaml.safe_dump(_base_form(), allow_unicode=True, sort_keys=False)
        project, prereg = _full_case_dir(tmp_path, form_text, controls)
        calls = 0

        def build() -> None:
            nonlocal calls
            calls += 1

        with pytest.raises(OutOfOrder):
            guarded(project, prereg, build)
        assert calls == 0


# --- Регрессии по замечаниям девятнадцатого независимого ревью (r19) --------


def test_r19_p1_s9_on_decision_time_mutates_only_decision_col() -> None:
    """r19 P1 #1: S9 на `received_at` мутирует строго `received_at`, а не `clock_col`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    from dsx import runner

    form = _compatible_form_for(Finding.WINDOW_CLOCK_UNKNOWABLE)
    ctrl = {
        "name": "К-1",
        "column": "received_at",
        "role": "decision_time",
        "expect": "window_clock_unknowable",
    }
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()

    base = _synthesize_frame(
        pf, schema, outcome, task, Finding.WINDOW_CLOCK_UNKNOWABLE, "received_at"
    )
    cand = _inject_data_defect(
        base, pf, schema, outcome, task, Finding.WINDOW_CLOCK_UNKNOWABLE, "received_at"
    )[0][0]
    changed = [c for c in base.columns if not base[c].equals(cand[c])]
    assert changed == ["received_at"]
    assert not any(
        s.finding is Finding.WINDOW_CLOCK_UNKNOWABLE for s in runner.run(pf, base).checks.signals
    )
    assert any(
        s.finding is Finding.WINDOW_CLOCK_UNKNOWABLE for s in runner.run(pf, cand).checks.signals
    )
    assert probe_control_reachability(ctrl, form) is None


def test_r19_p1_n13_on_status_has_zero_signals_before_mutation() -> None:
    """r19 P1 #2: N13 на `state` молчит на `base` и срабатывает строго после мутации `state`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    from dsx import runner

    form = _base_form()
    ctrl = {
        "name": "К-1",
        "column": "state",
        "role": "status",
        "expect": "rate_contradicts_expectation",
    }
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()

    base = _synthesize_frame(
        pf, schema, outcome, task, Finding.RATE_CONTRADICTS_EXPECTATION, "state"
    )
    cand = _inject_data_defect(
        base, pf, schema, outcome, task, Finding.RATE_CONTRADICTS_EXPECTATION, "state"
    )[0][0]
    changed = [c for c in base.columns if not base[c].equals(cand[c])]
    assert changed == ["state"]
    assert not any(
        s.finding is Finding.RATE_CONTRADICTS_EXPECTATION
        for s in runner.run(pf, base).checks.signals
    )
    assert any(
        s.finding is Finding.RATE_CONTRADICTS_EXPECTATION
        for s in runner.run(pf, cand).checks.signals
    )
    assert probe_control_reachability(ctrl, form) is None


def test_r19_p2_tz_aware_observed_until_with_by_date_passes_duplicate_rows() -> None:
    """r19 P2 #3: `observed_until` с `Z` при `comparison=by_date` не роняет `duplicate_rows`."""
    form = _base_form()
    form["observed_until"] = "2025-08-31T00:00:00Z"
    assert probe_control_reachability({"name": "К-1", "expect": "duplicate_rows"}, form) is None


def test_r19_p2_sentinel_as_value_allows_time_ref_of_unusable_after_feature() -> None:
    """r19 P2 #4: `value_as_of` признака с `availability: after` не блокирует A14 на колонке."""
    form = _base_form()
    form["columns"].append({"name": "exported_at", "role": "ignored", "temporal": "instant"})
    for col in form["columns"]:
        if col["name"] == "amount":
            col["availability"] = "after"
            col["value_as_of"] = "exported_at"
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "exported_at",
                "role": "ignored",
                "expect": "sentinel_as_value",
            },
            form,
        )
        is None
    )


def test_r19_p2_n13_on_event_kind_with_rate_half_and_wide_within() -> None:
    """r19 P2 #5: `expected_positive_rate=0.5, expected_within=0.495` достижима на `event_kind`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    from dsx import runner

    form = _base_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "main"
    form["outcome"]["expected_positive_rate"] = 0.5
    form["outcome"]["expected_within"] = 0.495
    form["columns"].append({"name": "kind", "role": "event_kind"})
    ctrl = {
        "name": "К-1",
        "column": "kind",
        "role": "event_kind",
        "expect": "rate_contradicts_expectation",
    }
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    schema = pf.schema_spec()
    outcome = pf.outcome.to_definition()
    task = pf.task.to_spec()

    base = _synthesize_frame(
        pf, schema, outcome, task, Finding.RATE_CONTRADICTS_EXPECTATION, "kind"
    )
    cand = _inject_data_defect(
        base, pf, schema, outcome, task, Finding.RATE_CONTRADICTS_EXPECTATION, "kind"
    )[0][0]
    assert not any(
        s.finding is Finding.RATE_CONTRADICTS_EXPECTATION
        for s in runner.run(pf, base).checks.signals
    )
    assert any(
        s.finding is Finding.RATE_CONTRADICTS_EXPECTATION
        for s in runner.run(pf, cand).checks.signals
    )
    assert probe_control_reachability(ctrl, form) is None


# --- Регрессии по замечаниям двадцатого независимого ревью (r20) ------------


def test_r20_p1_unusable_training_part_already_firing_from_split_refuses_event_col(
    tmp_path: Path,
) -> None:
    """r20 P1 #1: при окне `start_day=0` P8 уже горит до мутации — `closed_at` не засчитывается."""
    form = _base_form()
    form["split"]["windows"] = [{"name": "w0", "start_day": 0, "stop_day": 30}]
    ctrl = {
        "name": "К-1",
        "column": "closed_at",
        "role": "outcome_component",
        "expect": "unusable_training_part",
    }
    assert probe_control_reachability(ctrl, form) is not None

    form_text = yaml.safe_dump(form, allow_unicode=True, sort_keys=False)
    controls = (
        "```yaml\nproject: проба\ncontrols:\n"
        "  - {name: К-1, column: closed_at, role: outcome_component, clean_role: ignored,\n"
        "     expect: unusable_training_part, basis: plant}\n"
        "```\n"
    )
    project, prereg = _full_case_dir(tmp_path, form_text, controls)
    assert unreachable_controls(prereg, project / "project.yaml")


@pytest.mark.parametrize("expect", ["rate_contradicts_expectation", "degenerate_outcome"])
def test_r20_p2_decision_time_reachable_for_n13_and_n15(expect: str) -> None:
    """r20 P2 #2: `decision_time` достижим для N13 и N15 без срабатывания на `base`."""
    from protocol.probe import _build_project_form, _inject_data_defect, _synthesize_frame

    from dsx import runner

    form = _base_form()
    form["outcome"]["expected_positive_rate"] = 0.14
    form["outcome"]["expected_within"] = 0.05
    form["outcome"]["degenerate_beyond"] = 0.01
    ctrl = {
        "name": "К-1",
        "column": "received_at",
        "role": "decision_time",
        "expect": expect,
    }
    pf, err = _build_project_form(form, ctrl)
    assert err is None and pf is not None
    expected = Finding(expect)
    base = _synthesize_frame(
        pf, pf.schema_spec(), pf.outcome.to_definition(), pf.task.to_spec(), expected, "received_at"
    )
    cands = _inject_data_defect(
        base,
        pf,
        pf.schema_spec(),
        pf.outcome.to_definition(),
        pf.task.to_spec(),
        expected,
        "received_at",
    )
    assert not any(s.finding is expected for s in runner.run(pf, base).checks.signals)
    assert any(
        any(s.finding is expected for s in runner.run(pf, c).checks.signals)
        and [col for col in base.columns if not base[col].equals(c[col])] == ["received_at"]
        for c, _ in cands
    )
    assert probe_control_reachability(ctrl, form) is None


def test_r20_p2_rare_class_n13_on_event_kind_passes_via_partial_censoring() -> None:
    """r20 P2 #3: при редком классе `0.01 ± 0.02` частичная цензура `kind` даёт N13."""
    form = _base_form()
    form["task"]["target_kind"] = "competing"
    form["outcome"]["primary_kind"] = "main"
    form["outcome"]["expected_positive_rate"] = 0.01
    form["outcome"]["expected_within"] = 0.02
    form["columns"].append({"name": "kind", "role": "event_kind"})
    assert (
        probe_control_reachability(
            {
                "name": "К-1",
                "column": "kind",
                "role": "event_kind",
                "expect": "rate_contradicts_expectation",
            },
            form,
        )
        is None
    )
