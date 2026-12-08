"""Порядок кейса, проверяемый до вызова построителя.

ЗАЧЕМ ОТДЕЛЬНО ОТ ЯДРА. `dsx` переносим: он принимает форму и данные и о
исследовательском протоколе не знает. Порядок кейсов — свойство этого проекта, а
не инструмента, и держать его в ядре значило бы обязать всякого, кто возьмёт
`dsx`, вести пре-регистрации и слепые контроли.

ЗАЧЕМ ВООБЩЕ. В девятнадцатом кейсе слепой контроль был проведён ПОСЛЕ первого
прогона, вопреки §5а, — автор нарушил порядок собственной рукой и записал это
ошибкой. Напоминание в инструкциях от повторения не спасает: оно уже там было.

ЧЕГО ЭТО НЕ ДАЁТ. Штатный путь защищён, обход — нет. Оператор с доступом к коду
вызовет построитель напрямую, и никакая проверка внутри репозитория этому не
помешает. Обещать большее нельзя.

СОВМЕСТИМОСТЬ. Проверки применяются с кейса, названного в `FROM_CASE`. У кейсов
2–20 отчёта контрольного прогона не существует, и достроить его задним числом
означало бы выдумать доказательство. Такие кейсы пропускаются с прямым словом
«не проверено», а не с молчанием.
"""

from __future__ import annotations

import datetime
import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictFloat,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from dsx.roles import Role
from protocol.probe import (
    FEATURE_ONLY_FIELDS,
    probe_control_reachability,
    validate_project_form,
)

FROM_CASE = 21
"""Кейс, с которого действует проверка порядка.

Тот же приём, что `GROUNDS_FROM_CASE` в сверке пре-регистраций: правило вводится
вперёд, опечатанные материалы прошлых кейсов не переписываются, а недостающие
доказательства называются недостающими.
"""

CASE_NUMBER = re.compile(r"prereg-case-(\d+)\.md$")
BLOCK = re.compile(r"```yaml\n(project:.*?)\n```", re.DOTALL)
DIGEST = re.compile(r"Отпечаток (бита пустоты|ответа): \*\*`([0-9a-f]{12})`\*\*")

SEALED = "blind-control.sealed.md"
EMPTY_BIT = "blind-control.empty.md"
BLIND_PATCH = "blind-control.patch"
CONTROL_RUN = "control-run.md"


class OutOfOrder(SystemExit):
    """Шаг протокола пропущен. Наследует SystemExit: прогон обязан прекратиться.

    Возбуждается ДО вызова построителя — иначе данные будут собраны и
    обработаны, а отказ придёт задним числом, когда работа уже сделана.
    """


def _case_number(prereg: Path) -> int | None:
    found = CASE_NUMBER.search(prereg.name)
    return int(found.group(1)) if found else None


ANY_BLOCK = re.compile(r"```yaml\n(.*?)\n```", re.DOTALL)


FENCE = re.compile(r"```([a-z0-9_+-]*)")
"""Единственная допустимая ограда в документе протокола: ```язык с начала строки, закрытие — ```."""


class _UniqueKeys(yaml.SafeLoader):
    """Загрузчик, отвергающий повтор ключа и ключ слияния `<<`.

    Обычный загрузчик оставляет последнее из повторённых значений: запись
    `found: [...]`, затем `found: []` проходила проверку пустой (шестое ревью
    PR #2). Ключ слияния прячет запись тем же способом и тоже отвергается.
    """

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise yaml.constructor.ConstructorError(
                    None, None, "ключ слияния `<<` прячет запись", key_node.start_mark
                )
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"ключ {key!r} повторён", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _strict(path: Path) -> bool:
    """Строгий разбор — для пре-регистраций с `FROM_CASE` и для прочих файлов протокола."""
    number = _case_number(path)
    return number is None or number >= FROM_CASE


def _refuse_fence(path: Path, number: int, why: str) -> OutOfOrder:
    return OutOfOrder(
        f"ОТКАЗ: {path.name}, строка {number}: {why}. Блок открывается строкой ```язык с "
        "начала строки и закрывается строкой ```; иначе разбор мог бы его не увидеть. "
        "Построитель не вызывался."
    )


def _load(path: Path, number: int, body: str) -> object:
    try:
        return yaml.load(body, Loader=_UniqueKeys)
    except yaml.YAMLError as exc:
        reason = str(exc).splitlines()[0]
        raise OutOfOrder(
            f"ОТКАЗ: блок YAML в {path.name} (строка {number}) не разобран ({reason}). Его "
            "содержимое потерялось бы молча. Построитель не вызывался."
        ) from None


def _blocks(path: Path, keys: tuple[str, ...]) -> list[dict]:
    """Все блоки YAML документа — по одной грамматике оград, ничего не пропуская молча.

    Шестое ревью PR #2: блок, где `project:` не первой строкой, битый YAML и
    повтор ключа прятали запись. Седьмое: ограды искались шаблонами, и блок в
    цитате (`> ```yaml`), блок-список и счёт оград при строчном ```yaml пропускали
    запись. Перечень неправильных оград неполон, поэтому задана одна ПРАВИЛЬНАЯ:
    строка ```язык с начала строки открывает блок, строка ``` закрывает; любая
    другая строка с ``` или ~~~ — отказ. Блок YAML обязан быть словарём.

    Блок другого языка не смеет упоминать `project` и ключи протокола как слова.
    Восьмое ревью PR #2: прежде такой блок РАЗБИРАЛСЯ и проверялся лишь на
    словарь верхнего уровня — список, вложенный JSON, битый YAML, неизвестный
    тег и `---` прятали запись. Проверка по тексту разбору не поддаётся.
    """
    # Байты, а не `read_text`: тот переводит и одиночный CR в LF, и проверка ниже
    # его бы не увидела (двенадцатое ревью PR #2). Заменяется только CRLF.
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if "\r" in text:
        number = text[: text.index("\r")].count("\n") + 1
        raise _refuse_fence(path, number, "одиночный возврат каретки")
    blocks: list[dict] = []
    language, start, body = None, 0, []
    for number, line in enumerate(text.split("\n"), 1):
        if language is None:
            opened = FENCE.fullmatch(line)
            if opened:
                language, start, body = opened.group(1), number, []
            elif "```" in line or "~~~" in line:
                raise _refuse_fence(path, number, "ограда блока не по правилу")
            continue
        if line != "```":
            if "```" in line or "~~~" in line:
                raise _refuse_fence(path, number, "ограда внутри блока")
            body.append(line)
            continue
        # Перевод строки перед закрывающей оградой — часть тела блока. Без него
        # свёрнутый скаляр `>` в последнем поле терял управляющий знак и проходил,
        # а тот же `>` в середине блока — нет (двенадцатое ревью PR #2).
        content = "".join(line + "\n" for line in body)
        if language == "yaml":
            block = _load(path, start, content)
            if not isinstance(block, dict):
                raise _refuse_fence(path, start, "блок YAML не словарь")
            blocks.append(block)
        else:
            named = sorted(
                {word for word in ("project", *keys) if re.search(rf"\b{word}\b", content)}
            )
            if named:
                kind = language or "без языка"
                raise _refuse_fence(path, start, f"ключи протокола {named} в блоке «{kind}»")
        language = None
    if language is not None:
        raise _refuse_fence(path, start, "блок не закрыт")
    return blocks


def declared(prereg: Path) -> dict:
    """Машиночитаемые объявления пре-регистрации — все блоки сразу.

    Блок протокола обязан нести `project:`. Повторное ревью показало, чем грозит
    обратное: контроли, объявленные в блоке без `project`, парсер не видел вовсе,
    и preflight считал, что контролей нет.

    С `FROM_CASE` разбор строгий (`_blocks`): `project` — на любой строке блока,
    битый YAML, повтор ключа и нестандартная ограда — отказ. Опечатанные
    документы старших кейсов разбираются прежним способом: правило вводится вперёд.
    """
    keys = _protocol_keys(prereg)
    if _strict(prereg):
        candidates = _blocks(prereg, keys)
        for block in candidates:
            if "project" not in block and set(block) & set(keys):
                raise OutOfOrder(
                    f"ОТКАЗ: в {prereg.name} есть машиночитаемый блок протокола "
                    f"({sorted(set(block) & set(keys))}) без `project`. "
                    "Такой блок не был бы связан с кейсом и потерялся бы молча. "
                    "Построитель не вызывался."
                )
        return _merge(block for block in candidates if "project" in block)

    text = prereg.read_text(encoding="utf-8")
    for found in ANY_BLOCK.finditer(text):
        try:
            block = yaml.safe_load(found.group(1))
        except yaml.YAMLError:
            continue
        if isinstance(block, dict) and any(key in block for key in keys):
            if "project" not in block:
                raise OutOfOrder(
                    f"ОТКАЗ: в {prereg.name} есть машиночитаемый блок протокола "
                    f"({sorted(set(block) & set(keys))}) без `project`. "
                    "Такой блок не был бы связан с кейсом и потерялся бы молча. "
                    "Построитель не вызывался."
                )
    return _merge(yaml.safe_load(found.group(1)) for found in BLOCK.finditer(text))


def _merge(blocks) -> dict:
    merged: dict = {}
    for block in blocks:
        for key, value in block.items():
            if key in merged and merged[key] != value:
                if isinstance(value, list):
                    merged[key] = merged[key] + value
                    continue
                # Молчаливая перезапись позволяла объявить `project: чужой`, а
                # следующим блоком — `project: свой`, и пройти проверку. Общий
                # парсер §5 такой конфликт отвергает; здесь он отвергался молча.
                raise OutOfOrder(
                    f"ОТКАЗ: объявление {key!r} повторено с другим значением "
                    f"({merged[key]!r} и {value!r}). Построитель не вызывался."
                )
            merged[key] = value
    return merged


STANDING, REMOVED, CHANGED = "стоит", "снят", "изменён"

CLEAN_ROLE = "clean_role"
"""Поле §5: роль, которую колонка носит БЕЗ контроля.

Прежде снятием считался переход в `ignored`, зашитый в код одной константой.
Четвёртое ревью показало, что это неверно с двух сторон сразу:

* `ignored` — законная РОЛЬ КОНТРОЛЯ: спрятать колонку, которая должна быть
  признаком, и есть подложенный дефект (`test_prereg_promises`, К-1). Такому
  контролю пути к состоянию «снят» не оставалось вовсе;
* честная роль колонки после снятия не обязана быть `ignored`: возврат
  `observation_reason → feature` — законное снятие, а отвергался как подмена.

Угадать честную роль ядру нечем: `ignored` в качестве умолчания совпадал бы с
честным ответом в части случаев и молча врал бы в остальных. Поэтому она
ОБЪЯВЛЯЕТСЯ, и объявление обязательно — контроль без него не принимается.
"""


def controls_without_clean_role(prereg: Path) -> list[str]:
    """Контроли с колонкой, но без допустимой объявленной исходной роли.

    Умолчание здесь запрещено: оно совпадало бы с честным ответом там, где
    колонка и правда снимается в `ignored`, и было бы неотличимо от
    невнимательности во всех прочих случаях.
    """
    broken = []
    for control in declared(prereg).get("controls", []):
        if not control.get("column"):
            continue
        if CLEAN_ROLE not in control:
            broken.append(f"{control['name']}: нет `{CLEAN_ROLE}`")
            continue

        clean_role = control[CLEAN_ROLE]
        if not isinstance(clean_role, str):
            broken.append(f"{control['name']}: `{CLEAN_ROLE}` не строка роли ({clean_role!r})")
            continue
        try:
            Role(clean_role)
        except ValueError:
            broken.append(
                f"{control['name']}: `{CLEAN_ROLE}` {clean_role!r} не входит в `dsx.roles.Role`"
            )
            continue
        if clean_role == control.get("role"):
            broken.append(
                f"{control['name']}: `{CLEAN_ROLE}` совпадает с ролью контроля "
                f"({control.get('role')!r}) — стоящий контроль неотличим от снятого"
            )
    return broken


def control_states(prereg: Path, form_path: Path) -> dict[str, str]:
    """Состояние каждого объявленного контроля: стоит, снят или изменён.

    Три состояния, а не два. Прежде их было два — «роль совпала» и «не
    совпала», — и второе накрывало собой и законное снятие, и подмену роли на
    любую другую. Подмена называется своим именем и отвергается.

    Контроль без объявленной исходной роли состояния не получает: угадывать её
    нечем, и `controls_without_clean_role` отвергает такой контроль раньше.
    """
    form = yaml.safe_load(form_path.read_text(encoding="utf-8")) or {}
    roles = {column["name"]: column.get("role") for column in form.get("columns", [])}
    states: dict[str, str] = {}
    for control in declared(prereg).get("controls", []):
        if not control.get("column") or CLEAN_ROLE not in control:
            continue
        роль = roles.get(control["column"])
        if роль == control.get("role"):
            states[control["name"]] = STANDING
        elif роль == control[CLEAN_ROLE]:
            states[control["name"]] = REMOVED
        else:
            states[control["name"]] = CHANGED
    return states


def _controls_are_standing(prereg: Path, form_path: Path) -> bool:
    """Стоят ли контроли §5 в формуляре прямо сейчас.

    Прогон с внесённым контролем — контрольный, и его отчёт обязан сохраниться
    отдельно: `report.md` перезаписывается следующим же прогоном, и к моменту
    записи вердикта от контрольного прогона не остаётся ничего, кроме прозы.
    """
    states = control_states(prereg, form_path)
    if not states:
        return False
    # ВСЕ, а не любой. Прежняя версия брала `any`, и один поставленный контроль
    # выдавал за поставленные все: прогон с половиной контролей считался
    # контрольным, а вторая половина не испытывалась вовсе.
    return all(state == STANDING for state in states.values())


def controls_partly_standing(prereg: Path, form_path: Path) -> list[str]:
    """Контроли, объявленные с колонкой, но НЕ стоящие в формуляре."""
    return [name for name, state in control_states(prereg, form_path).items() if state != STANDING]


def controls_changed_beyond_removal(prereg: Path, form_path: Path) -> list[str]:
    """Контроли, чья колонка получила роль, не равную ни объявленной, ни `ignored`."""
    return [name for name, state in control_states(prereg, form_path).items() if state == CHANGED]


CONTRADICTIONS = {
    "value_revised_after_decision": (
        "value_as_of",
        "проверка S10 пропускает случай, когда объявленный момент фиксации равен "
        "моменту решения: `checks/premise_check.py` — «if fixed == decision.name: "
        "continue». Находка недостижима по построению",
    ),
}
"""Известные противоречия «ожидаемая находка ↔ объявление, при котором проверка молчит».

РЕЕСТР, А НЕ АНАЛИЗАТОР. Здесь ровно то, на чём проект уже обжёгся, — сейчас
один случай, найденный двадцатым кейсом. Копировать условия молчания всех
проверок в отдельный модуль запрещено: копия разойдётся с оригиналом при первой
же правке проверки, и разойдётся молча.

Пополняется, когда противоречие найдено кейсом. Не раньше.

НАЗВАННЫЙ ПРЕДЕЛ: реестр проверяет ОБЪЯВЛЕНИЕ, а не данные. Достижимость,
зависящая от значений, им не проверяется, и предварительная проверка объявления
не является доказательством того, что проверка сработает на настоящих данных.
"""


def _form_with_sibling_controls(
    form: dict[str, Any],
    controls: list[dict[str, Any]],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Восстановить контрольные роли остальных контролей при снятии связанных контролей."""
    raw_columns = form.get("columns")
    if not isinstance(raw_columns, list):
        return form
    valid_roles = {r.value for r in Role}
    current_col = current.get("column")
    sibling_roles: dict[str, str] = {}
    for other in controls:
        if other is current:
            continue
        col = other.get("column")
        role = other.get("role")
        if (
            isinstance(col, str)
            and col != current_col
            and isinstance(role, str)
            and role in valid_roles
        ):
            sibling_roles[col] = role
    if not sibling_roles:
        return form
    patched_columns: list[Any] = []
    for item in raw_columns:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            name = item["name"]
            if name in sibling_roles:
                updated = dict(item)
                updated["role"] = sibling_roles[name]
                if sibling_roles[name] != Role.FEATURE.value:
                    if "availability" not in item:
                        updated["availability"] = "unknown"
                    for field in FEATURE_ONLY_FIELDS:
                        updated.pop(field, None)
                patched_columns.append(updated)
                continue
        patched_columns.append(item)
    patched_form = dict(form)
    patched_form["columns"] = patched_columns
    return patched_form


def unreachable_controls(prereg: Path, form_path: Path) -> list[str]:
    """Контроли, чья ожидаемая находка недостижима при их же объявлении (DS-005).

    Двадцатый кейс: К-2 требовал `value_revised_after_decision` от колонки,
    объявленной с `value_as_of`, равным моменту решения. Роль была свободна,
    сверка §5 промолчала — она проверяет ИСПОЛНИМОСТЬ, — и контроль всё равно
    не мог сработать. Третий случай одного рода: кейсы 13, 18, 20.

    Вместо копирования условий проверок проба `probe_control_reachability`
    прогоняет настоящее ядро `run_checks(ALL_CHECKS, ...)` на синтетическом
    мире стенда той же формы для каждого объявленного контроля.
    """
    raw = yaml.safe_load(form_path.read_text(encoding="utf-8"))
    form = raw if isinstance(raw, dict) else {}
    form_error = validate_project_form(form)
    if form_error is not None:
        return [f"формуляр {form_path.name} невалиден — {form_error}"]
    raw_controls = declared(prereg).get("controls", [])
    if raw_controls is None:
        raw_controls = []
    if not isinstance(raw_controls, list):
        return [
            f"раздел `controls` должен быть списком, получено {type(raw_controls).__name__}"
        ]
    broken: list[str] = []
    controls: list[dict] = []
    for idx, item in enumerate(raw_controls):
        if not isinstance(item, dict):
            broken.append(
                f"запись controls[{idx}] должна быть отображением, получено {item!r}"
            )
        else:
            controls.append(item)
    for control in controls:
        effective_form = _form_with_sibling_controls(form, controls, control)
        reason = probe_control_reachability(control, effective_form)
        if reason is not None:
            broken.append(reason)
    return broken


def evidence_against_artifacts(project: Path, prereg: Path) -> list[str]:
    """Отпечатки доказательства против НАСТОЯЩИХ файлов кейса.

    Отдельной функцией, потому что читателей двое: `preflight` перед прогоном и
    `audit_case_artifacts` при общей проверке. Третье ревью показало, зачем это
    нужно: обход принимал доказательство с `form: x` и `manifest: y` и возвращал
    пустой список. Зелёный обход при таком доказательстве не говорил о привязке
    к форме и данным ничего.

    Годность самого документа здесь НЕ проверяется — это забота вызывающего:
    негодное доказательство и доказательство от другой формы суть разные отказы
    и должны называться по-разному.
    """
    evidence = read_control_run(project)
    if evidence is None:
        return []
    problems: list[str] = []
    if evidence.get("case") != _case_number(prereg):
        problems.append(
            f"доказательство контрольного прогона относится к кейсу "
            f"{evidence.get('case')!r}, а прогоняется {_case_number(prereg)!r} — "
            "отчёт другого кейса снятия не разрешает"
        )
    if evidence.get("manifest") != _fingerprint(project / "manifest.yaml"):
        problems.append(
            "доказательство получено на других данных — отпечаток манифеста не совпадает; "
            "контрольный прогон и чистый обязаны идти по одной выгрузке"
        )
    allowed_forms = {evidence["form"]}
    if "form_without_blind_patch" in evidence:
        allowed_forms.add(evidence["form_without_blind_patch"])
    if _form_identity(project / "project.yaml", _control_roles(prereg)) not in allowed_forms:
        problems.append(
            "форма изменилась не только снятием контролей (и откатом слепого патча) — "
            "доказательство получено на другой форме; отпечаток слеп лишь к роли "
            "контрольной колонки (и к полям только для `feature` при переходе через "
            f"границу `feature ↔ не-feature`), пока роль равна объявленной в §5 либо `{CLEAN_ROLE}`"
        )
    return problems


def fired_against_the_control_run(project: Path, prereg: Path) -> list[str]:
    """Расхождения между объявленным `fired` и отчётом контрольного прогона.

    `fired` пишет автор, а отчёт порождает ядро. Совпадение двух записей автора
    доказательством не является; совпадение записи автора с выводом ядра —
    является.
    """
    block = declared(prereg)
    spent = {item["name"]: item for item in block.get("spent_controls", [])}
    if not spent:
        return []
    report = project / "report" / CONTROL_RUN
    if not report.is_file():
        return [f"объявлено снятие контролей, а доказательства прогона нет: {report}"]

    evidence = read_control_run(project)
    if evidence is None:
        return [
            f"доказательство контрольного прогона негодно — {control_run_defect(project)}: {report}"
        ]
    if evidence.get("case") != _case_number(prereg):
        return [
            f"доказательство относится к кейсу {evidence.get('case')!r}, "
            f"а сверяется кейс {_case_number(prereg)!r}"
        ]

    found = set(evidence.get("findings") or [])
    problems: list[str] = []
    for control in block.get("controls", []):
        record = spent.get(control["name"])
        if record is None or not isinstance(record.get("fired"), bool):
            continue
        seen = str(control.get("expect", "")) in found
        if record["fired"] and not seen:
            problems.append(
                f"{control['name']}: объявлен сработавшим, но находки "
                f"{control.get('expect')!r} в отчёте контрольного прогона нет"
            )
        if not record["fired"] and seen:
            problems.append(
                f"{control['name']}: объявлен промолчавшим, а находка "
                f"{control.get('expect')!r} в отчёте контрольного прогона есть"
            )
    return problems


ANALOGS = "analogs.md"
"""Второй этап поиска аналогов: решения на ТОМ ЖЕ наборе, после опечатывания."""

ANALOG_SOURCES = ("github", "kaggle", "openml")

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

VISIBLE = frozenset("LNPS")
"""Старшая буква категории Unicode видимого знака: буква, цифра, пунктуация, символ."""

DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)  # fmt: skip
"""Default_Ignorable_Code_Point из DerivedCoreProperties.txt Unicode: знаки, которые
отображаются как ничто. Среди них заполнители категории Lo (U+3164, U+115F, U+1160,
U+FFA0), формально входящие в L — восьмое ревью PR #2."""


def _ignorable(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in DEFAULT_IGNORABLE)


def _visible(value: str) -> str:
    """Текст — это хотя бы один видимый знак и ни одного управляющего.

    Шестое ревью PR #2: `"\\0"` и `"\\u200b"` проходили как непустые строки;
    седьмое — одиночные метки `U+FE0F`, `U+034F` (категория Mn). Перечень
    невидимого всегда неполон, поэтому задан перечень ВИДИМОГО: хотя бы одна
    буква, цифра, знак препинания или символ (категории L, N, P, S), не из
    Default_Ignorable_Code_Point. Предел: U+2800 (пустой шаблон Брайля) по Unicode
    видимый символ и проходит.
    """
    if any(unicodedata.category(char) == "Cc" for char in value):
        raise ValueError("управляющий символ в тексте")
    if not any(unicodedata.category(char)[0] in VISIBLE and not _ignorable(char) for char in value):
        raise ValueError("в тексте нет видимого знака")
    return value


_Text = Annotated[
    str,
    StringConstraints(strict=True, min_length=1),
    AfterValidator(_visible),
]
"""Непустой видимый текст. `true`, число, пробелы или невидимые знаки — не текст.

Проверяется в том виде, в каком записан, без обрезки краёв. Одиннадцатое ревью
PR #2: обрезка шла ДО `_visible`, и `"\\tTabPFN\\n"` проходил, хотя управляющий
знак в тексте запрещён. Тот же корень, что у ссылки в десятом круге: строка
молча исправлялась до проверки. Следствие: свёрнутый блок YAML `>` оставляет
перевод строки в конце и отвергается — нужен `>-`."""

_Asked = Annotated[list[_Text], Field(min_length=1)]


HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
"""Часть имени хоста по RFC 1123: буквы, цифры, дефис не с краю, до 63 символов."""

_HTTP_URL = TypeAdapter(HttpUrl)

URL_ASCII = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
)
"""Знаки, допустимые в ссылке по RFC 3986, — только ASCII. Unicode — это уже IRI (RFC 3987):
национальное имя пишется через IDNA (`xn--…`), путь — через percent-encoding. Девятое ревью
PR #2: прежде не-ASCII буквы допускались и подменялись на `a` перед сверкой с грамматикой."""

PERCENT_BROKEN = re.compile(r"%(?![0-9A-Fa-f]{2})")

_UNRESERVED = r"[A-Za-z0-9\-._~]"
_PCHAR = rf"(?:{_UNRESERVED}|%[0-9A-Fa-f]{{2}}|[!$&'()*+,;=:@])"
HTTP_GRAMMAR = re.compile(
    rf"(?i:https?)://[A-Za-z0-9.\-]+(?::[0-9]+)?(?:/{_PCHAR}*)*"
    rf"(?:\?(?:{_PCHAR}|[/?])*)?(?:#(?:{_PCHAR}|[/?])*)?"
)
"""Ссылка http(s) по RFC 3986, Appendix A, без userinfo: scheme://host[:port][/path][?query]
[#fragment]. Сверяется сырая строка, без подстановок."""


def _web_link(value: str) -> str:
    """Ссылка http(s): разбор стандартным разборщиком, имя хоста — по RFC 1123.

    Разборщик pydantic отвергает негодный порт, схему и IPv4 и переводит
    национальное имя в IDNA. Имя хоста он не проверяет — `a..b`, `-a.com`,
    `a_b.com` проходят, — поэтому части имени сверяются с RFC 1123, а у старшей
    части обязана быть буква: IP-адрес вместо имени ссылкой на аналог не считается.

    Прежде проверка была самодельной — «схема и точка в хосте» — и четвёртое
    ревью PR #2 провело через неё `https://a.b:badport/x` и `https://a..b/x`.
    Восьмое — что он чинит и разделители (`https:kaggle.com`, `https:////…`) и
    пустой userinfo (`https://@…`): поэтому сырая строка сверяется с грамматикой
    RFC 3986 целиком. Шестое показало, что разборщик ЧИНИТ часть негодных ссылок молча
    (`\\` в `/`, невидимый знак выбрасывает), а хранится исходная строка: поэтому
    сырая строка проверяется до разбора — недопустимые знаки, `%` без двух цифр,
    — и длина имени хоста (не больше 253 знаков) после.
    Существует ли страница — не проверяется: это содержание, а не форма.
    """
    bad = [char for char in value if char not in URL_ASCII]
    if bad:
        raise ValueError(f"в ссылке недопустимые знаки {bad!r}: разборщик исправил бы их молча")
    if PERCENT_BROKEN.search(value):
        raise ValueError("`%` без двух шестнадцатеричных цифр (RFC 3986, 2.1)")
    if not HTTP_GRAMMAR.fullmatch(value):
        raise ValueError("ссылка вне грамматики RFC 3986 для http(s): scheme://host[:port]/…")
    try:
        url = _HTTP_URL.validate_python(value)
    except ValidationError as exc:
        raise ValueError(f"не ссылка http(s): {exc.errors()[0]['msg']}") from None
    if url.username is not None or url.password is not None:
        raise ValueError("учётные данные в ссылке")
    if len(url.host or "") > 253:
        raise ValueError("имя хоста длиннее 253 знаков (RFC 1035: не больше 255 октетов)")
    labels = (url.host or "").split(".")
    if (
        len(labels) < 2
        or not all(HOST_LABEL.fullmatch(label) for label in labels)
        or labels[-1].isdigit()
    ):
        raise ValueError(f"имя хоста {url.host!r} не по RFC 1123")
    return value


_Link = Annotated[
    str,
    StringConstraints(strict=True, min_length=1),
    AfterValidator(_web_link),
]
"""Ссылка проверяется в том виде, в каком записана. Десятое ревью PR #2: прежде
она наследовала `_Text` с обрезкой краёв, и `\\u00A0https://…\\u3000` доходила
до проверки ASCII уже без Unicode-пробелов — запись проходила на обоих этапах."""

PERCENT = re.compile(r"%([0-9A-Fa-f]{2})")
UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _link_key(value: str) -> str:
    """Тождество ссылок: синтаксическая нормализация RFC 3986 §6.2.2, без фрагмента.

    Пятое ревью PR #2: `https://kaggle.com/x` и `https://Kaggle.COM/x` проходили
    двумя аналогами — ссылка разбиралась, а повторы сверялись по исходной строке.

    Разборщик сводит регистр схемы и хоста, порт по умолчанию, точки в пути и
    IDNA; здесь добавлено остальное из §6.2.2 — регистр `%xx` и раскодирование
    незарезервированных символов, — а фрагмент отброшен: он не часть ресурса.
    НЕ сводится то, что стандарт тождеством не считает: `http` и `https`, слэш
    на конце, `www.`. Одна ли это страница, знает сервер, а не форма записи.
    """

    def unescape(match: re.Match) -> str:
        char = chr(int(match.group(1), 16))
        return char if char in UNRESERVED else f"%{match.group(1).upper()}"

    normalized = str(_HTTP_URL.validate_python(value)).split("#", 1)[0]
    return PERCENT.sub(unescape, normalized)


class _Form(BaseModel):
    """Строгая форма: точные типы, лишние поля — ошибка (опечатка в имени тоже)."""

    model_config = ConfigDict(strict=True, extra="forbid")


class _Queries(_Form):
    github: _Asked
    kaggle: _Asked
    openml: _Asked


class _Reference(_Form):
    """Опорный результат вместе с условиями, в которых он получен."""

    metric: _Text
    value: StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)]
    split: Literal["random", "time", "group", "unknown"]
    population: _Text


class _Found(_Form):
    url: _Link
    reference_result: _Reference | None = None
    """Может отсутствовать: не всякий аналог публикует результат."""


class _Decision(_Form):
    url: _Link
    reason: _Text


class _Analogs(_Form):
    date: object
    queries: _Queries
    found: list[_Found]
    taken: list[_Decision]
    rejected: list[_Decision]
    pitfalls: list[_Text]

    @field_validator("date")
    @classmethod
    def _iso_date(cls, value: object) -> object:
        """Дата ГГГГ-ММ-ДД. YAML читает её как `date`; строку — только этого вида.

        `date.fromisoformat` принимает и '20260929', поэтому вид сверяется отдельно.
        `datetime` — подкласс `date` и отвергается: нужна дата, а не момент.
        """
        if type(value) is datetime.date:
            day = value
        elif isinstance(value, str) and ISO_DATE.fullmatch(value):
            day = datetime.date.fromisoformat(value)
        else:
            raise ValueError("не дата ГГГГ-ММ-ДД")
        if day > datetime.date.today():
            raise ValueError(f"дата поиска {day} позже сегодняшней")
        return value


def analogs_defects(block: object) -> list[str]:
    """Чем запись об аналогах не дотягивает до доказательства поиска.

    ДВА ЭТАПА. Первый — аналоги на ДРУГИХ наборах той же задачи — пишется в
    пре-регистрацию и опечатывается вместе с ней: дата, вписанная автором, ничего
    бы не удостоверила, а опечатывание уже есть. Второй — решения на том же
    наборе — читается только после опечатывания: чужие ноутбуки показывают
    значения колонок и известные утечки, и предсказания подгонялись бы под них.

    ЧЕГО ЭТО НЕ ДАЁТ. Проверяется форма записи, а не честность поиска. Запросы
    можно выдумать, найденное — не записать. Пустой список запросов, однако, не
    проходит: «ничего не найдено» без запросов неотличимо от «не искал».

    ФОРМА — СХЕМОЙ, А НЕ ЗАПЛАТАМИ. Первая версия проверяла наличие полей и
    читала `null` как пустой список; ревью PR #1 нашло это, и типы были
    залатаны поле за полем. Повторное ревью PR #2 нашло следующие дыры того же
    рода — `date: '20260929'` и `reference_result: {metric: true, value: false,
    split: []}` без `population`. Заплата на каждое поле оставляет непроверенным
    соседнее, поэтому форма задана строгой схемой: точные типы, «ничего» — это
    `[]`, лишние и опечатанные поля — ошибка.

    ГРАНИЦА ФОРМЫ. Проверяется: типы и обязательные поля; ссылка — http(s),
    разобранная стандартным разборщиком, с именем хоста по RFC 1123, без учётных
    данных; одна ссылка в разном написании — повтор (RFC 3986 §6.2.2); дата не
    позже сегодняшней; запросы по
    каждому источнику непусты; каждый найденный аналог имеет
    ровно одно решение, и каждое решение — о найденном (третье ревью PR #2:
    `url: 'x'` и решение при пустом `found` проходили). НЕ проверяется —
    содержание: существует ли страница, относится ли аналог к задаче, правдивы
    ли запросы и причины. `https://example.com` с причиной «проверен» форму
    пройдёт; это предел, а не дыра.
    """
    if not isinstance(block, dict):
        return ["блока `analogs` нет"]
    try:
        record = _Analogs.model_validate(block)
    except ValidationError as exc:
        return [
            f"`{'.'.join(str(part) for part in error['loc'])}`: {error['msg']}"
            for error in exc.errors()
        ]
    found = [_link_key(item.url) for item in record.found]
    decided = [_link_key(entry.url) for entry in (*record.taken, *record.rejected)]
    defects = [f"аналог {url} найден дважды" for url in sorted(set(found)) if found.count(url) > 1]
    defects += [
        f"решение дважды об аналоге {url}" for url in sorted(set(decided)) if decided.count(url) > 1
    ]
    defects += [
        f"аналог {url} найден, но не взят и не отвергнут" for url in found if url not in decided
    ]
    defects += [
        f"решение об аналоге {url}, которого нет в `found`" for url in decided if url not in found
    ]
    return defects


_Share = Annotated[StrictFloat, Field(gt=0, lt=1, allow_inf_nan=False)]
_NonNegative = (
    Annotated[StrictInt, Field(ge=0)] | Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)]
)


class _Method(_Form):
    """Метод сравнения: всё, что меняет его прогноз, названо до данных."""

    name: _Text
    version: _Text
    settings: Annotated[dict[_Text, object], Field(min_length=1)]
    """Настройки явно: пустой словарь значил бы «умолчания версии», а они меняются.
    Имя параметра — видимый текст (одиннадцатое ревью: `{"": null}` проходил);
    значение — любое: `null` и список бывают законными значениями."""
    preprocessing: _Text


class _Contender(_Method):
    checkpoint: _Text
    """Какие именно веса: у предобученной модели версия пакета их не называет."""


class _Metric(_Form):
    name: Literal["roc_auc", "average_precision", "brier", "log_loss"]
    """Одна первичная метрика из тех, что проект считает. Направление разницы
    следует из имени: у потерь — действующий минус претендент."""
    definition: _Text


class _Bootstrap(_Form):
    confidence: _Share
    method: _Text
    unit: _Text
    repeats: Annotated[StrictInt, Field(gt=0)]
    seed: StrictInt


class _Challenger(_Form):
    """Спецификация претендента — поля правила «Претендент» в AGENTS.md."""

    challenger: _Contender
    incumbent: _Method
    metric: _Metric
    min_improvement: _NonNegative
    tuning: Literal["none"]
    """В кейсе подбора нет ни у кого; объявляется явно, а не подразумевается."""
    split: _Text
    bootstrap: _Bootstrap
    window_predictions: _Text
    """Как получены прогнозы по окнам — класс 19 журнала повторов."""
    on_failure: _Text
    """Что делается при нехватке памяти, пределе объёма, техническом отказе."""
    measurement_order: _Text
    license: _Text


class _NoChallenger(_Form):
    none: _Text
    """Причина, по которой претендента нет."""


def challenger_defects(block: object) -> list[str]:
    """Чем объявление претендента не дотягивает до правила «Претендент».

    ОБЯЗАТЕЛЬНО С `FROM_CASE` — в любом виде. Либо полная спецификация, либо
    `none: <причина>`. Отсутствие блока не читается как «претендента нет»:
    умолчание, совпадающее с честным ответом, неотличимо от невнимательности.

    ГРАНИЦА ФОРМЫ. Проверяется: все поля правила на месте, типы точные, лишних
    нет; настройки непусты; метрика — одна из считаемых проектом; доля
    доверия в (0, 1); повторов больше нуля; минимальное улучшение не
    отрицательно; подбор объявлен отсутствующим. НЕ проверяется — исполнение:
    что сравнение прошло именно так, что прогнозы по окнам получены объявленным
    способом, что лицензия прочитана. Это разбирается в вердикте; ревью
    `cb6f25f` требует и проверки исполнения — здесь её нет, это предел.
    """
    if not isinstance(block, dict):
        return ["блока `challenger` нет — объявите претендента или `none: <причина>`"]
    schema = _NoChallenger if set(block) == {"none"} else _Challenger
    try:
        schema.model_validate(block)
    except ValidationError as exc:
        return [
            f"`{'.'.join(str(part) for part in error['loc'])}`: {error['msg']}"
            for error in exc.errors()
        ]
    return []


def preflight(project: Path, prereg: Path) -> None:
    """Проверить порядок. Возбуждает OutOfOrder, называя недостающий шаг."""
    if not prereg.is_file():
        raise OutOfOrder(
            f"ОТКАЗ: пре-регистрации нет по пути {prereg}. Ошибка имени или пути молча "
            "отключала бы весь механизм — это не совместимость, а дыра. "
            "Построитель не вызывался."
        )

    # Симлинк не смеет выдавать один кейс за другой: имя ссылки и имя цели
    # обязаны говорить об одном номере.
    resolved = prereg.resolve()
    if _case_number(prereg) != _case_number(resolved):
        raise OutOfOrder(
            f"ОТКАЗ: {prereg.name} указывает на {resolved.name} — номер кейса в имени "
            "ссылки расходится с целью. Построитель не вызывался."
        )
    prereg = resolved
    number = _case_number(prereg)
    if number is None:
        raise OutOfOrder(
            f"ОТКАЗ: {prereg.name!r} не опознан как пре-регистрация кейса — ожидается "
            "имя вида `prereg-case-N.md`. Историческое исключение применяется только к "
            "ПОДТВЕРЖДЁННОМУ номеру, а не к нераспознанному документу. "
            "Построитель не вызывался."
        )

    # ИДЕНТИЧНОСТЬ ПРОВЕРЯЕТСЯ ДО исторического исключения. Иначе документ
    # чужого кейса, поданный под старым номером, отключал защиту целиком —
    # ровно то, что нашло повторное ревью.
    declared_project = declared(prereg).get("project")
    if declared_project is None:
        raise OutOfOrder(
            f"ОТКАЗ: {prereg.name} не объявляет `project` машиночитаемо. Связать "
            "пре-регистрацию с прогоняемым кейсом нечем, и историческое исключение "
            "по одному лишь имени файла не выдаётся. Построитель не вызывался."
        )
    if declared_project != project.name:
        raise OutOfOrder(
            f"ОТКАЗ: пре-регистрация объявляет проект {declared_project!r}, а прогоняется "
            f"{project.name!r}. Сверять кейс с чужой пре-регистрацией нельзя. "
            "Построитель не вызывался."
        )

    if number < FROM_CASE:
        # Исторический кейс: доказательств у него нет, достраивать их нельзя.
        # Это НЕ обычный успех проверки, и говорится об этом вслух.
        print(
            f"  протокол: кейс {number} старше {FROM_CASE} — порядок НЕ ПРОВЕРЕН, "
            "доказательств у него не существует"
        )
        return

    первый_этап = analogs_defects(declared(prereg).get("analogs"))
    if первый_этап:
        raise OutOfOrder(
            f"ОТКАЗ: в {prereg.name} нет годной записи об аналогах на других наборах — "
            f"{'; '.join(первый_этап)}. Первый этап поиска опечатывается вместе с "
            "пре-регистрацией. Построитель не вызывался."
        )

    претендент = challenger_defects(declared(prereg).get("challenger"))
    if претендент:
        raise OutOfOrder(
            f"ОТКАЗ: в {prereg.name} нет годного объявления претендента — "
            f"{'; '.join(претендент)}. Спецификация опечатывается вместе с "
            "пре-регистрацией: после данных она стала бы подбором. "
            "Построитель не вызывался."
        )

    if not (project / "manifest.yaml").is_file():
        raise OutOfOrder(
            f"ОТКАЗ: данные не собраны — нет {project / 'manifest.yaml'}. Построитель не вызывался."
        )

    sealed = project / SEALED
    if not sealed.is_file():
        raise OutOfOrder(
            f"ОТКАЗ: слепой контроль не внесён — нет {sealed}. §5а требует провести "
            "его ДО первого прогона. Построитель не вызывался."
        )

    text = prereg.read_text(encoding="utf-8")
    written = {kind: value for kind, value in DIGEST.findall(text)}
    if len(written) < 2:
        raise OutOfOrder(
            "ОТКАЗ: в §5а вписаны не оба отпечатка слепого контроля. Вписать их "
            "нужно ДО прогона: после него запись перестаёт быть обещанием. "
            "Построитель не вызывался."
        )

    actual = {
        "бита пустоты": hashlib.sha256((project / EMPTY_BIT).read_bytes()).hexdigest()[:12]
        if (project / EMPTY_BIT).is_file()
        else None,
        "ответа": hashlib.sha256(sealed.read_bytes()).hexdigest()[:12],
    }
    for kind, value in written.items():
        if actual.get(kind) != value:
            raise OutOfOrder(
                f"ОТКАЗ: отпечаток {kind} в §5а не сходится с файлом контроля. "
                "Либо вписан не тот, либо файл изменён после запечатывания. "
                "Построитель не вызывался."
            )

    записка = project / ANALOGS
    if not записка.is_file():
        raise OutOfOrder(
            f"ОТКАЗ: второй этап поиска аналогов не записан — нет {записка}. Решения "
            "на том же наборе читаются после опечатывания и до первого прогона. "
            "Построитель не вызывался."
        )
    второй = declared(записка)
    if второй.get("project") != project.name:
        raise OutOfOrder(
            f"ОТКАЗ: {записка.name} объявляет проект {второй.get('project')!r}, а "
            f"прогоняется {project.name!r}. Построитель не вызывался."
        )
    второй_этап = analogs_defects(второй.get("analogs"))
    if второй_этап:
        raise OutOfOrder(
            f"ОТКАЗ: запись второго этапа поиска аналогов негодна — "
            f"{'; '.join(второй_этап)}. Построитель не вызывался."
        )

    # ПОРЯДОК ВЕТВЕЙ ЗДЕСЬ ЗНАЧИМ, и он проверяется тестами. Сначала — пригодно ли
    # объявление контроля вообще (есть исходная роль), затем — в каком состоянии
    # колонка, и лишь затем — достижима ли ожидаемая находка.
    #
    # Прежде `unreachable_controls` стоял первым, и подмена роли, совпавшая с
    # недостижимой находкой, получала отказ «недостижима» вместо «не снятие
    # контроля». Спецификация при этом обещала обратное — «до всех прочих
    # ветвей». Найдено четвёртым ревью.
    безосновательные = controls_without_clean_role(prereg)
    if безосновательные:
        raise OutOfOrder(
            f"ОТКАЗ: контроли объявлены без исходной роли — {'; '.join(безосновательные)}. "
            f"Без `{CLEAN_ROLE}` снятие контроля неотличимо от подмены роли, а угадать "
            "честную роль колонки ядру нечем. Построитель не вызывался."
        )

    подменены = controls_changed_beyond_removal(prereg, project / "project.yaml")
    if подменены:
        raise OutOfOrder(
            f"ОТКАЗ: контрольным колонкам {подменены} назначена роль, не равная ни "
            f"объявленной в §5, ни `{CLEAN_ROLE}`. Это не снятие контроля, а смена "
            "смысла колонки: прогон пойдёт по другой форме, чем объявлено. "
            "Построитель не вызывался."
        )

    unreachable = unreachable_controls(prereg, project / "project.yaml")
    if unreachable:
        raise OutOfOrder(
            "ОТКАЗ: контроль требует находки, недостижимой при его же объявлении. "
            + "; ".join(unreachable)
            + ". Построитель не вызывался."
        )

    block = declared(prereg)
    evidence = read_control_run(project)
    named = [c["name"] for c in block.get("controls", []) if c.get("column")]

    # ПЕРЕХОДЫ. Проверяется не наличие файлов, а допустимость самого перехода.
    # Повторное ревью показало четыре состояния, которые прежняя версия
    # пропускала: половина контролей, чистый прогон без объявленного снятия,
    # снятие при стоящих контролях и ложный `fired`.
    missing = controls_partly_standing(prereg, project / "project.yaml")

    if block.get("spent_controls"):
        # СНЯТИЕ. Прогон чистый: доказательство обязано существовать, быть по
        # схеме, относиться к этому кейсу — и форма обязана ОТЛИЧАТЬСЯ от
        # контрольной, иначе контроли на самом деле не сняты.
        if evidence is None:
            raise OutOfOrder(
                f"ОТКАЗ: объявлено снятие контролей, а доказательство контрольного прогона "
                f"негодно — {control_run_defect(project)} "
                f"({project / 'report' / CONTROL_RUN}). "
                "Снятие без прогона означает, что контроль пропущен. "
                "Построитель не вызывался."
            )
        расхождения = evidence_against_artifacts(project, prereg)
        if расхождения:
            raise OutOfOrder("ОТКАЗ: " + "; ".join(расхождения) + ". Построитель не вызывался.")
        if not missing:
            raise OutOfOrder(
                "ОТКАЗ: объявлено снятие контролей, а в формуляре они всё ещё стоят. "
                "Прогон не чистый. Построитель не вызывался."
            )
        problems = fired_against_the_control_run(project, prereg)
        if problems:
            raise OutOfOrder(
                "ОТКАЗ: объявленный исход контролей расходится с доказательством "
                "прогона: " + "; ".join(problems) + ". Построитель не вызывался."
            )
    elif named and evidence is None:
        # ПЕРВЫЙ ПРОГОН. Все объявленные контроли обязаны стоять — не часть.
        if missing:
            raise OutOfOrder(
                f"ОТКАЗ: контроли {missing} объявлены в §5, доказательства контрольного "
                "прогона нет, а в формуляре они не стоят. Первый прогон обязан идти СО "
                "ВСЕМИ объявленными контролями. Построитель не вызывался."
            )
    elif named and evidence is not None and missing:
        # Контроли сняты, доказательство есть, а снятие не объявлено. Прогон
        # выглядит чистым, но §5 об этом не знает: исход контролей нигде не
        # записан, и вердикт будет опираться на память автора.
        raise OutOfOrder(
            f"ОТКАЗ: контроли {missing} сняты с формуляра, доказательство прогона есть, "
            "а `spent_controls` в пре-регистрации не объявлены. Снятие обязано быть "
            "записано вместе с исходом. Построитель не вызывался."
        )


def guarded(project: Path, prereg: Path, build: Callable[[], object]) -> object:
    """Штатный путь кейса: порядок проверяется, и лишь потом зовётся построитель.

    ЗАЧЕМ ОТДЕЛЬНАЯ ФУНКЦИЯ. «Построитель не вызывается» до сих пор держалось на
    дисциплине автора: он обязан был позвать `preflight` сам и раньше сборки.
    Тест со счётчиком, ставивший вызов построителя строкой НИЖЕ `preflight`
    внутри `pytest.raises`, не проверял ничего: исключение прерывает блок само,
    и счётчик остался бы нулевым при любой реализации, включая пустую. Найдено
    третьим ревью.

    Здесь порядок задан кодом: `build` недостижим иначе как через `preflight`, и
    это можно проверить обоими исходами — отказом и разрешением.

    НАЗВАННЫЙ ПРЕДЕЛ. Ни один кейс этой функцией пока не пользуется: кейсы 2–20
    старше механизма, двадцать первый не начат. И обход остаётся возможен —
    построитель зовётся напрямую тем, у кого есть доступ к коду.
    """
    preflight(project, prereg)
    return build()


PROTOCOL_KEYS = (
    "controls",
    "promises",
    "spent_controls",
    "lost_bets",
    "predictions",
    "analogs",
    "challenger",
)

FORWARD_KEYS = ("analogs", "challenger")
"""Ключи, введённые с `FROM_CASE`: в документах старших кейсов блоком протокола не считаются.

Независимое ревью PR #1: добавление `analogs` в `PROTOCOL_KEYS` действовало при
разборе ДО исторического выхода, и пре-регистрация двадцатого кейса с блоком
`analogs: {}` без `project` получала отказ, которого прежде не было. В настоящих
документах 2–20 такого блока нет, но правило вводится вперёд, а не назад.
"""


def _protocol_keys(path: Path) -> tuple[str, ...]:
    """Ключи протокола для документа: у пре-регистраций старше `FROM_CASE` — без новых."""
    number = _case_number(path)
    if number is not None and number < FROM_CASE:
        return tuple(key for key in PROTOCOL_KEYS if key not in FORWARD_KEYS)
    return PROTOCOL_KEYS


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_OCTAL = re.compile(r"\\([0-3][0-7]{2})")
_GIT_ESCAPES = {"\\t": "\t", "\\n": "\n", "\\r": "\r", '\\"': '"', "\\\\": "\\"}
HEX12 = re.compile(r"^[0-9a-f]{12}$")


def _unquote_git_path(path: str) -> str:
    """Снять кавычки и C-экранирование пути, выдаваемое `git diff` при `core.quotePath=true`."""
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path
    inner = path[1:-1]
    out = bytearray()
    i = 0
    while i < len(inner):
        if inner[i] == "\\" and i + 1 < len(inner):
            octal = _GIT_OCTAL.match(inner, i)
            if octal:
                out.append(int(octal.group(1), 8))
                i += 4
                continue
            pair = inner[i : i + 2]
            if pair in _GIT_ESCAPES:
                out.extend(_GIT_ESCAPES[pair].encode("utf-8"))
                i += 2
                continue
        out.extend(inner[i].encode("utf-8"))
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _normalize_patch_path(header_path: str) -> str | None:
    """Нормализовать путь из строк `--- ` / `+++ ` патча; `None` для `/dev/null` и мусора."""
    cleaned = _unquote_git_path(header_path.split("\t", 1)[0].strip())
    if not cleaned or cleaned == "/dev/null":
        return None
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned


def _patch_path_matches_project_yaml(path: str, project_name: str | None) -> bool:
    """Совпадает ли путь с формуляром `project.yaml` именно этого проекта."""
    if project_name is None:
        return path == "project.yaml" or path.endswith("/project.yaml")
    return (
        path == "project.yaml"
        or path == f"{project_name}/project.yaml"
        or path.endswith(f"/{project_name}/project.yaml")
    )


def _reverse_apply_form_patch(
    form_text: str, patch_text: str, *, project_name: str | None = None
) -> str | None:
    """Откатить в памяти правку `project.yaml` из unified diff (`blind-control.patch`).

    Возвращает исходный текст `project.yaml` до патча либо `None`, если патч
    не затрагивает `project.yaml` этого проекта или не откатывается чисто и
    однозначно. Никаких вызовов `git` и никаких записей на диск.
    """
    patch_lines = patch_text.replace("\r\n", "\n").splitlines()
    hunks: list[tuple[int, int, int, list[str]]] = []
    target_sections = 0
    idx = 0
    while idx < len(patch_lines):
        line = patch_lines[idx]
        if (
            line.startswith("--- ")
            and idx + 1 < len(patch_lines)
            and patch_lines[idx + 1].startswith("+++ ")
        ):
            old_path = _normalize_patch_path(line[4:])
            new_path = _normalize_patch_path(patch_lines[idx + 1][4:])
            idx += 2
            if (
                old_path is not None
                and new_path is not None
                and _patch_path_matches_project_yaml(old_path, project_name)
                and _patch_path_matches_project_yaml(new_path, project_name)
            ):
                target_sections += 1
                if target_sections > 1:
                    return None
                while idx < len(patch_lines) and not patch_lines[idx].startswith("diff --git "):
                    if (
                        patch_lines[idx].startswith("--- ")
                        and idx + 1 < len(patch_lines)
                        and patch_lines[idx + 1].startswith("+++ ")
                    ):
                        break
                    match = _HUNK_HEADER.match(patch_lines[idx])
                    if not match:
                        idx += 1
                        continue
                    old_count = int(match.group(2)) if match.group(2) is not None else 1
                    new_start = int(match.group(3))
                    new_count = int(match.group(4)) if match.group(4) is not None else 1
                    idx += 1
                    body: list[str] = []
                    seen_old = 0
                    seen_new = 0
                    while idx < len(patch_lines):
                        cur = patch_lines[idx]
                        if cur.startswith("diff --git ") or _HUNK_HEADER.match(cur):
                            break
                        if (
                            cur.startswith("--- ")
                            and idx + 1 < len(patch_lines)
                            and patch_lines[idx + 1].startswith("+++ ")
                        ):
                            break
                        if cur == "" and seen_old >= old_count and seen_new >= new_count:
                            # Разделительная пустая строка после заполненного ханка.
                            idx += 1
                            break
                        body.append(cur)
                        if cur == "" or cur[0] == " ":
                            seen_old += 1
                            seen_new += 1
                        elif cur[0] == "+":
                            seen_new += 1
                        elif cur[0] == "-":
                            seen_old += 1
                        idx += 1
                    hunks.append((old_count, new_start, new_count, body))
            continue
        idx += 1

    if not hunks:
        return None

    parsed_hunks: list[tuple[int, int, list[str], list[str]]] = []
    for _old_count, new_start, new_count, body in hunks:
        after: list[str] = []
        before: list[str] = []
        for entry in body:
            if entry.startswith("\\"):
                continue
            if entry == "":
                after.append("")
                before.append("")
            elif entry[0] == " ":
                after.append(entry[1:])
                before.append(entry[1:])
            elif entry[0] == "+":
                after.append(entry[1:])
            elif entry[0] == "-":
                before.append(entry[1:])
            else:
                return None
        parsed_hunks.append((new_start, new_count, after, before))

    # Ханки обязаны идти строго по возрастанию и без перекрытия диапазонов.
    for i in range(len(parsed_hunks) - 1):
        cur_start, _, cur_after, _ = parsed_hunks[i]
        next_start = parsed_hunks[i + 1][0]
        if cur_start >= next_start or cur_start + len(cur_after) > next_start:
            return None

    lines = form_text.replace("\r\n", "\n").splitlines()
    upper_bound = len(lines)
    for new_start, new_count, after, before in reversed(parsed_hunks):
        if after:
            pos = new_start - 1
            if pos + len(after) > upper_bound:
                return None
            if 0 <= pos and lines[pos : pos + len(after)] == after:
                chosen = pos
            else:
                matches = [
                    pos_i
                    for pos_i in range(0, upper_bound - len(after) + 1)
                    if lines[pos_i : pos_i + len(after)] == after
                ]
                if len(matches) != 1:
                    return None
                chosen = matches[0]
            lines[chosen : chosen + len(after)] = before
            upper_bound = chosen
        else:
            if new_count != 0 or not (0 <= new_start <= upper_bound):
                return None
            lines[new_start:new_start] = before
            upper_bound = new_start

    return "\n".join(lines) + "\n"


def _form_identity_from_dict(form: dict, control_roles: dict[str, tuple]) -> str:
    columns = []
    for column in form.get("columns", []):
        разрешённые = control_roles.get(column.get("name"))
        снимаемая = разрешённые is not None and column.get("role") in разрешённые
        if снимаемая:
            crosses_feature = Role.FEATURE.value in разрешённые and any(
                role != Role.FEATURE.value for role in разрешённые
            )
            drop = FEATURE_ONLY_FIELDS | {"role"} if crosses_feature else {"role"}
            columns.append({k: v for k, v in column.items() if k not in drop})
        else:
            columns.append(column)
    skeleton = {**{k: v for k, v in form.items() if k != "columns"}, "columns": columns}
    return hashlib.sha256(
        yaml.safe_dump(skeleton, allow_unicode=True, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def _form_identity(form_path: Path, control_roles: dict[str, tuple]) -> str:
    """Отпечаток формы, слепой РОВНО к одному разрешённому переходу.

    Законное снятие контроля меняет форму — и сравнивать её отпечаток целиком
    нельзя: чистый прогон обязан отличаться от контрольного. Но отличаться он
    обязан ТОЛЬКО этим.

    Поэтому роль контрольной колонки опускается, но лишь пока она равна одной из
    ДВУХ объявленных: роли контроля либо исходной роли `clean_role`. Всякая
    третья в отпечаток входит и его меняет. Прежняя версия опускала роль
    контрольной колонки безусловно, и перевод `feature → outcome` проходил как
    снятие — блокирующая находка третьего ревью.

    Когда разрешённый переход пересекает границу `feature ↔ не-feature`,
    `ColumnSpec` запрещает поля окна признака, направления и `measured_at` вне
    роли `feature`. Поэтому у такой снимаемой колонки опускаются и
    `FEATURE_ONLY_FIELDS`; прочие поля (`availability`, `value_as_of`,
    `source_of_claim`, `temporal` и т.д.) остаются в отпечатке.

    НАЗВАННЫЙ ПРЕДЕЛ: отпечаток хранится одним 12-значным хешем, поэтому для
    совпадения контрольной и чистой форм `FEATURE_ONLY_FIELDS` опускаются
    симметрично на обоих концах перехода `crosses_feature`. Если контрольная
    колонка ещё стоит в роли `feature`, правка её `window_*` / `direction` /
    `measured_at` отпечаток не изменит.
    """
    form = yaml.safe_load(form_path.read_text(encoding="utf-8")) or {}
    return _form_identity_from_dict(form, control_roles)


def _form_identity_without_blind_patch(
    project: Path, control_roles: dict[str, tuple]
) -> str | None:
    """Отпечаток `project.yaml` после отката `blind-control.patch` в памяти (DS-012)."""
    patch_path = project / BLIND_PATCH
    form_path = project / "project.yaml"
    if not patch_path.is_file() or not form_path.is_file():
        return None
    try:
        form_text = form_path.read_text(encoding="utf-8")
        patch_text = patch_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    reverted = _reverse_apply_form_patch(form_text, patch_text, project_name=project.name)
    if reverted is None:
        return None
    try:
        parsed = yaml.safe_load(reverted)
    except yaml.YAMLError:
        return None
    if not isinstance(parsed, dict):
        return None
    columns = parsed.get("columns", [])
    if not isinstance(columns, list) or not all(isinstance(col, dict) for col in columns):
        return None
    return _form_identity_from_dict(parsed, control_roles)


def _control_roles(prereg: Path) -> dict[str, tuple]:
    """Колонка контроля → пара ролей, между которыми переход разрешён."""
    return {
        c["column"]: (c.get("role"), c.get(CLEAN_ROLE))
        for c in declared(prereg).get("controls", [])
        if c.get("column") and CLEAN_ROLE in c
    }


def _fingerprint(path: Path) -> str:
    """Отпечаток файла — двенадцать знаков, как у слепого контроля."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else ""


def save_control_run(project: Path, prereg: Path, findings: Iterable[object]) -> Path | None:
    """Записать доказательство контрольного прогона — списком находок, не прозой.

    ПОЧЕМУ НЕ КОПИЯ ОТЧЁТА. Первая версия копировала `report.md` и искала в нём
    имя находки. Отчёт печатает `signal.detail` — человеческую фразу, — а не
    `finding.value`: в настоящем отчёте двадцатого кейса строк `sentinel_as_value`
    и `non_stationary_target` ноль вхождений. Сверка не работала вовсе, и unit-тесты
    этого не показывали, потому что фикстуры писались в том же формате, в каком
    сверка искала. Класс 1 журнала повторов, седьмой случай.

    Здесь берутся `Finding` прямо из результата прогона — устойчивые
    идентификаторы, порождённые ядром.

    ПРИВЯЗКА. Доказательство хранит номер кейса, отпечатки формы и манифеста.
    Отчёт другого кейса или прогон по другой форме опознаётся и не принимается:
    пустой либо чужой файл может появиться копированием, без всякой
    злонамеренной правки кода.
    """
    number = _case_number(prereg)
    if number is None or number < FROM_CASE:
        return None
    if not _controls_are_standing(prereg, project / "project.yaml"):
        return None

    target = project / "report" / CONTROL_RUN
    if target.is_file():
        return None  # первый контрольный прогон и есть тот, о котором говорит §5

    roles = _control_roles(prereg)
    current_form = _form_identity(project / "project.yaml", roles)
    payload: dict[str, Any] = {
        "case": number,
        "form": current_form,
        "manifest": _fingerprint(project / "manifest.yaml"),
        "findings": sorted(str(getattr(f, "value", f)) for f in findings),
    }
    clean_form = _form_identity_without_blind_patch(project, roles)
    if clean_form is not None and clean_form != current_form:
        payload["form_without_blind_patch"] = clean_form

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )
    return target


IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def read_control_run(project: Path) -> dict | None:
    """Прочитать доказательство. None — его нет, оно нечитаемо или не по схеме.

    СХЕМА ПРОВЕРЯЕТСЯ, а не предполагается. Первая версия принимала любой
    словарь с ключом `findings`, и повторное ревью показало, чем это кончается:
    `findings: null` превращался в пустое множество, `findings: {a: false}` — в
    множество ключей. Негодный документ становился ПОЛОЖИТЕЛЬНЫМ доказательством:
    при `fired: false` сверка молчала, потому что находок «не было».

    Пустой список — законное доказательство промолчавшего контроля. Отсутствие
    списка, `null` и отображение — не список, и это разные вещи.
    """
    return _control_run(project / "report" / CONTROL_RUN)[0]


def control_run_defect(project: Path) -> str:
    """Почему доказательство не годится — одной фразой для текста отказа.

    Отказ, называющий «нет либо не по схеме», не различает отсутствующий файл,
    испорченные байты и годный YAML без отпечатков. Прекратить прогон мало:
    причина должна быть названа, иначе отказ читается как поломка инструмента.
    """
    return _control_run(project / "report" / CONTROL_RUN)[1]


def _control_run(path: Path) -> tuple[dict | None, str]:
    """Доказательство и причина непригодности. Пустая причина — документ годен."""
    if not path.is_file():
        return None, "файла доказательства нет"
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None, "файл есть, но он не текст в UTF-8 — читать доказательство нечем"
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError:
        return None, "файл есть, но он не разбирается как YAML"
    if not isinstance(loaded, dict):
        return None, "верхний уровень доказательства — не отображение"
    # `bool` — подкласс `int`, и `case: true` проходил проверку на целое. Ветвь
    # обещала «case не целое» и обещания не исполняла: документ признавался
    # годным, а отказ приходил позже и о другом. Найдено четвёртым ревью.
    case = loaded.get("case")
    if isinstance(case, bool) or not isinstance(case, int):
        return None, "в доказательстве нет числового `case` — с каким кейсом его сверять, неясно"
    findings = loaded.get("findings")
    if not isinstance(findings, list) or not all(
        isinstance(item, str) and IDENTIFIER.match(item) for item in findings
    ):
        return None, (
            "`findings` — не список имён находок; `null` и отображение списком не являются "
            "и обращались бы в пустое множество, то есть в положительное доказательство"
        )
    if not all(
        isinstance(loaded.get(field), str) and loaded.get(field) for field in ("form", "manifest")
    ):
        return None, "в доказательстве нет непустых отпечатков `form` и `manifest`"
    if "form_without_blind_patch" in loaded:
        clean = loaded["form_without_blind_patch"]
        if not isinstance(clean, str) or not HEX12.fullmatch(clean):
            return None, "в доказательстве негодный отпечаток `form_without_blind_patch`"
    return loaded, ""


VERDICT_ROW = re.compile(r"^\|\s*(P-\d+)\s*\|[^|]*\|\s*([^|]+?)\s*\|", re.MULTILINE)
STOPPING_ROW = re.compile(r"^\| (\d+) — [^|]*\|[^|]*\|([^|]*)\|", re.MULTILINE)


def lost_bets_against_verdict(prereg: Path, verdict: Path) -> list[str]:
    """Проигранная ставка обязана быть видна в разрешении предсказаний.

    Номер предсказания в механизм НЕ зашивается: связь идёт через объявление
    `predictions` с полем `rests_on`, а какое именно предсказание опирается на
    обещания, говорит сама пре-регистрация.

    Проверяется одно: при непустом `lost_bets` предсказание, опирающееся на
    `promises`, в вердикте не разрешено сбывшимся.

    ЧЕГО НЕ ДАЁТ: механизм читает слово в колонке итога и не понимает
    содержания. «Не сбылось» можно написать и там, где всё исполнено.
    """
    block = declared(prereg)
    if not block.get("lost_bets") or not verdict.is_file():
        return []
    resting = {
        item["id"] for item in block.get("predictions", []) if item.get("rests_on") == "promises"
    }
    if not resting:
        return [
            "объявлены проигравшие ставки, но ни одно предсказание не объявило "
            "`rests_on: promises` — связь с вердиктом проверить нечем"
        ]

    outcomes = dict(VERDICT_ROW.findall(verdict.read_text(encoding="utf-8")))
    problems: list[str] = []
    for number in sorted(resting):
        итог = outcomes.get(number, "")
        if not итог:
            problems.append(f"{number} опирается на обещания, но в вердикте не разрешено")
        elif итог.lower().lstrip("*").startswith("сбылось"):
            problems.append(
                f"{number} опирается на обещания, ставка проиграна, а в вердикте записано {итог!r}"
            )
    return problems


def fired_against_the_ledger(prereg: Path, ledger: Path) -> list[str]:
    """Промолчавший контроль не может числиться в учёте полным успехом.

    Проверка СЛАБАЯ намеренно, и это признано при согласовании: сильная
    потребовала бы машиночитаемого учёта правила остановки, то есть
    переписывания всех прежних строк задним числом.

    Читается колонка «Контроли» строки этого кейса: при `fired: false` она
    обязана говорить о молчании. Слова о молчании механизм знает по списку —
    он не понимает прозу, он ищет в ней признак.
    """
    block = declared(prereg)
    silent = [
        item["name"] for item in block.get("spent_controls", []) if item.get("fired") is False
    ]
    if not silent or not ledger.is_file():
        return []
    number = _case_number(prereg)
    for found, controls in STOPPING_ROW.findall(ledger.read_text(encoding="utf-8")):
        if int(found) != number:
            continue
        if any(слово in controls.lower() for слово in ("промолчал", "не сработал", "молчал")):
            return []
        return [
            f"контроли {silent} объявлены промолчавшими, а строка учёта кейса {number} "
            f"о молчании не говорит: {controls.strip()!r}"
        ]
    return [f"контроли {silent} промолчали, а строки кейса {number} в учёте нет вовсе"]


def audit_case_artifacts(docs: Path, projects: Path) -> list[str]:
    """Обход НАСТОЯЩИХ материалов кейсов: связи проверяются здесь, а не в тестах.

    До этого обхода сверки `fired`, `lost_bets` и учёта существовали только как
    функции, вызываемые из синтетических unit-тестов. Противоречие в живой
    пре-регистрации не сделало бы общую команду красной: помощник был написан, а
    защита — нет. Разница между «функция существует» и «правило действует» ровно
    в этом обходе.

    Кейсы старше `FROM_CASE` пропускаются: доказательств у них не существует, и
    достраивать их задним числом нельзя.
    """
    problems: list[str] = []
    ledger = docs / "stopping-rule.md"
    for prereg in sorted(docs.glob("prereg-case-*.md")):
        number = _case_number(prereg)
        if number is None or number < FROM_CASE:
            continue
        block = declared(prereg)
        name = block.get("project")
        if not name:
            problems.append(f"{prereg.name}: не объявлен project — сверить кейс не с чем")
            continue
        project = projects / name
        if not project.is_dir():
            continue  # формуляр ещё не написан: обещание не наступило

        problems += [
            f"{prereg.name}: {item}" for item in evidence_against_artifacts(project, prereg)
        ]
        problems += [
            f"{prereg.name}: {item}" for item in fired_against_the_control_run(project, prereg)
        ]
        problems += [f"{prereg.name}: {item}" for item in fired_against_the_ledger(prereg, ledger)]
        problems += [
            f"{prereg.name}: {item}"
            for item in lost_bets_against_verdict(prereg, docs / f"case{number}-verdict.md")
        ]
        problems += [
            f"{prereg.name}: {item}"
            for item in unreachable_controls(prereg, project / "project.yaml")
        ]
    return problems
