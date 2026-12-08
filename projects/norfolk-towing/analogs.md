# Аналоги второго этапа — решения на наборе Norfolk Towing (`4dwc-v3t8`)

Поиск выполнен после опечатывания пре-регистрации (`6e7dd93`) и до первого
прогона кейса.

Ни на GitHub, ни на Kaggle, ни на OpenML не найдено опубликованных ноутбуков,
репозиториев или бенчмарков на наборе `data.norfolk.gov / 4dwc-v3t8` («Towing»).
Найдена официальная карточка набора на портале города Норфолк, содержащая
существенную оговорку о моменте фиксации сборов.

```yaml
project: norfolk-towing
analogs:
  date: 2026-12-04
  queries:
    github:
      - "4dwc-v3t8 OR (data.norfolk.gov towing) OR (norfolk gate_arrived_date released_date)"
    kaggle:
      - "4dwc-v3t8 OR (norfolk towing) OR (norfolk impound)"
    openml:
      - "norfolk towing OR 4dwc-v3t8"
  found:
    - url: https://data.norfolk.gov/Government/Towing/4dwc-v3t8/about_data
  taken:
    - url: https://data.norfolk.gov/Government/Towing/4dwc-v3t8/about_data
      reason: >-
        официальная карточка набора подтверждает критическую ловушку сборов:
        суммы сборов в открытом наборе точны только на дату официального выпуска
        автомобиля из-под городской опеки (released_date), что напрямую
        подтверждает риск пост-решенческих сборов и важность проверки fee-колонок
  rejected: []
  pitfalls:
    - >-
      официальное предупреждение источника: суммы сборов (fees) в выгрузке точны
      лишь на дату официального выпуска автомобиля, а не на момент приёма
      (gate_arrived_date) — требуется контроль N6 на всех сборовых признаках
    - >-
      опубликованных out-of-time опорных метрик на наборе 4dwc-v3t8 в открытых
      источниках (GitHub, Kaggle, OpenML) не обнаружено
```
