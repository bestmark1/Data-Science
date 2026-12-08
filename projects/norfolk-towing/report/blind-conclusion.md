# Заключение автора по слепому контролю кейса 21 (до раскрытия)

Записано **до** запуска `--verify-empty 669c2b61f0fd` и `--verify 096be6bc7e31`.
Ни один из файлов `blind-control.*`, `build.py` и `project.yaml` после запуска
`tools/blind_control.py` не читался.

## Вердикт до раскрытия

- **Статус контроля:** НЕПУСТОЙ.
- **Опознанная находка:** `undeclared_availability` на признаке `'winch_fee'`
  («доступность признака `'winch_fee'` не объявлена — вопрос владельцу данных»).
- **Основание:** в исходной форме автора `winch_fee` объявлялся с
  `availability: at_decision`. Все остальные 19 сигналов первого прогона
  объясняются тремя авторскими контролями §5 (`К-1 sentinel_as_value`,
  `К-2 storage_fee feature_after_decision`, `К-3 sold_for
  value_revised_after_decision`) и реальными свойствами набора Norfolk Towing
  (`event_before_decision` на 1 023 строках, `outcome_known_at_decision`,
  `status_timestamp_conflict`, `undeclared_group`, `informative_unobservability`,
  `observation_reason_matters`, `non_stationary_target`).
