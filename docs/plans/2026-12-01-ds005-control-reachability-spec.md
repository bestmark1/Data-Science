# Спецификация DS-005: проба подключения контроля на мире стенда той же формы

**1 декабря 2026.** Задача `DS-005` (`docs/backlog.md`, `docs/stopping-rule.md#разбор-причин-до-траты-бюджета-29-сентября-2026`, долг из `docs/case20-verdict.md`).

## Проблема

Сейчас `protocol.preflight.unreachable_controls` ловит недостижимость ожидаемой находки ровно для одного случая — `value_revised_after_decision` при `value_as_of == decision_time` (таблица `CONTRADICTIONS`).

Копировать условия молчания всех 36 проверок в `protocol/preflight.py` нельзя: копия разойдётся с ядром при первой правке проверки. При этом любая ошибка объявления контроля в §5 — опечатка в `expect`, выключенная предпосылка в `task` (`has_process: false`, `is_stream: false`, `object_lifetime`), неподходящая роль/доступность/поле колонки, отсутствие `expected_positive_rate` или `expected_direction`, либо находка, не порождаемая `ALL_CHECKS` — делает контроль неспособным сработать до первого прогона.

## Единое правило (проба на мире стенда той же формы)

Вместо реестра частных запретов достижимость каждого контроля проверяется **самим ядром `dsx.checks.run_checks(ALL_CHECKS, ctx)`** на синтетическом мире стенда (`dsx.evals.registry.ALL`), адаптированном под форму проекта (`project.yaml`).

Ядро `src/dsx/` не изменяется: проба живёт в `protocol/` (например, `protocol/probe.py` с вызовом и реэкспортом из `protocol/preflight.py`) и использует только публичный интерфейс `dsx.*`.

### 1. Какие контроли проверяются и в каком порядке

- Порог совместимости: `FROM_CASE = 21` (исторические кейсы 2–20 не затрагиваются).
- Места вызова (где живёт правило):
  1. `protocol/preflight.py:preflight()` — строго в том же месте, где сейчас вызывается `unreachable_controls(prereg, project / "project.yaml")`: **после** `controls_without_clean_role` и `controls_changed_beyond_removal`, и **до** ветвей переходов (`spent_controls` / первый прогон). Порядок ветвей не меняется.
  2. `protocol/preflight.py:audit_case_artifacts()` — проверка живых кейсов `>= FROM_CASE`.
  3. Публичная функция `probe_control_reachability(control: dict, form: dict) -> str | None` (возвращает `None`, если находка достижима, либо диагностическую причину отказа) для прямого вызова до опечатывания и модульных тестов.

### 2. Алгоритм пробы для одного контроля `control` и формы `form`

1. **Проверка имени находки `expect`:**
   - `expect` обязан быть непустой строкой и значением `dsx.evals.case.Finding`. Иначе — отказ (неизвестный вид находки).
   - Найти все проверки `ALL_CHECKS`, у которых `expected in check.detects`. Если таких проверок нет — отказ (находка не порождается проверками `ALL_CHECKS` на таблице решений и не может появиться в `control-run.md`).
2. **Проверка наличия механизма в каталоге `dsx.evals.registry.ALL`:**
   - Проверить, что в `ALL` существует хотя бы один положительный кейс (`not bundle.case.expectation.is_negative_control`), у которого `expected in bundle.case.expectation.findings`.
   - Если таких кейсов нет — отказ с явным указанием, что в стенде нет механизма воспроизведения этой находки через `ALL_CHECKS`.
3. **Построение синтетического мира той же формы и запуск ядра (единый путь без обходных веток):**
   - Формуляр `project.yaml` валидируется напрямую штатным `dsx.project.ProjectForm.model_validate` (с подстановкой контрольной роли `control["role"]` для `control["column"]` и проверкой `require_supported`). Неполный или невалидный `project.yaml` (включая форму без секций `task`/`outcome`/`split`) отвергается на этом шаге и не допускает вызова построителя.
   - На временном диапазоне формы (до `observed_until`) синтезируется `DataFrame` 1-в-1 под колонки и роли формы, проверяемый дефект подкладывается строго в данные (без удаления строк и без изменения посторонних колонок: для `column`-контроля мутируется строго `control["column"]`, за исключением проверок временных метаданных признака/срока `S7`/`S9`/`S10`, где само ядро `premise_check.py` по контракту читает не значения признака/срока, а объявленную на нём временную колонку-спутник `measured_at` / `window.clock` / `value_as_of` и называет в `signal.detail` сам признак/срок), с проверкой участия колонки в проверке и точной грамматики `signal.detail`, после чего запускается штатный **`dsx.runner.run(form, frame)`** (сплит, `purge_overlapping_train`, `ALL_CHECKS`, `SampleLedger`, без записи файлов). Любой отказ `ProjectForm.model_validate` или `dsx.runner.run` до получения отчёта считается недостижимостью.
4. **Вердикт:**
   - Если `any(s.finding == expected for s in report.signals)` (с учётом точного соответствия `control["column"]` для колоночных находок) хотя бы на одном кандидате/кейсе — контроль **достижим** (`None`).
   - Если **ни один** кейс-механизм не выдал `expected` — контроль **недостижим**; вернуть понятную строку отказа:
     - имя контроля, `expect`, имя колонки (если есть);
     - если релевантные проверки (`expected in c.detects`) попали в `report.skipped` — назвать их и невыполненные предпосылки `task`;
     - для случая `CONTRADICTIONS` (`value_revised_after_decision` при `value_as_of == decision_time`) сохранить в диагностике упоминание `checks/premise_check.py` (обратная совместимость с `test_a_control_whose_finding_is_unreachable_is_refused`).

## Названные пределы

1. Проба доказывает **достижимость по форме и объявлению** (что проверка вообще включена и способна сработать при данном контракте колонки/задачи/исхода), но **не доказывает**, что дефект сработает на конкретных значениях настоящих данных (например, при слишком слабой силе утечки ниже порога N6 или отсутствии заглушек в данных — это по-прежнему проверяется контрольным прогоном и `basis: counted`).
2. `src/dsx/` не изменяется; `tools/check.py` не запускает реальных кейсов и не ходит в сеть.

## Критерии приёмки

1. Контроль с недостижимой находкой отвергается `preflight` (до вызова построителя) и `audit_case_artifacts` **для разных видов находок**, не только `value_revised_after_decision`:
   - неизвестный `expect` (опечатка) → отказ;
   - находка вне `ALL_CHECKS` (например, `sample_already_spent` или `row_inflation_on_join`) → отказ;
   - выключенная предпосылка в `task`: `status_timestamp_conflict` / `post_treatment_missingness` при `has_process: false` → отказ; при `has_process: true` → проходит (обратный исход);
   - `missing_period` / `truncated_tail` при `is_stream: false` → отказ; при `is_stream: true` → проходит (обратный исход);
   - противоречивое объявление `outcome`: `rate_contradicts_expectation` без `expected_positive_rate` → отказ; с объявленным `expected_positive_rate` → проходит (обратный исход);
   - противоречивое объявление `outcome`: `mixed_temporal_comparison` при `date`/`instant` и `comparison: by_date` (или при `OutcomeContractError` до `run_checks`) → отказ; при `temporal: month` с обеих сторон (когда `dsx.runner.run` доходит до `run_checks` и порождает сигнал A10) → проходит (обратный исход);
   - противоречивое объявление колонки: `value_revised_after_decision` при `value_as_of == decision_time` → отказ (с упоминанием `premise_check.py`); при `value_as_of != decision_time` → проходит;
   - противоречивое объявление колонки: `direction_contradicts_domain` без `direction` → отказ; с `direction` → проходит;
   - противоречивое объявление колонки: `feature_after_decision` при `role: ignored` или `undeclared_group` при `role: group_id` (в §5) → отказ; при `role: feature` / `role: ignored` соответственно → проходит;
   - контроль без `column` (`undeclared_group`, `surrogate_key_as_entity`, `duplicate_rows`) при совместимой форме → проходит;
   - контроль после снятия (`spent_controls` + колонка переведена в `clean_role: ignored`) → не даёт ложного отказа, т.к. проба оценивает контрольную роль из §5.
2. Покрытие всех 40 видов находок из `dsx.evals.registry.ALL` на реальных `ProjectForm`: тест подтверждает, что каждый из 38 видов находок, достижимых через штатный `dsx.runner.run`, проходит пробу (`probe_control_reachability` возвращает `None`), а 2 вида, перехватываемые до `run_checks` в `dsx.runner.run` (`feature_window_overlap`, снимаемый `purge_overlapping_train`, и `undeclared_temporal_kind`, отклоняемый `OutcomeContractError`), честно отвергаются пробой.
3. Все существующие 1682+ тестов и `ruff` (`tools/check.py`) и `scripts/verify.py --git-diff main..HEAD` проходят без сбоев; исторические кейсы 2–20 не затронуты; порядок ветвей в `preflight` сохранён.
