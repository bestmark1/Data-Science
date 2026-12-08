# Аналоги второго этапа — решения на наборе NY LTCOP (`fxkb-sqzm`)

Поиск выполнен 2026-12-08 после опечатывания пре-регистрации (`6534a85`) и
строго до первого прогона кейса.

Ни на GitHub, ни на Kaggle, ни на OpenML не найдено опубликованных ноутбуков,
репозиториев или бенчмарков на наборе `data.ny.gov / fxkb-sqzm` («Long Term
Care Ombudsman Program Complaint Detail Report: Beginning 2020», опубликован
NYSOFA 2026-02-12). Найдена официальная карточка набора на портале штата
Нью-Йорк (`data.ny.gov`), подтверждающая семантику колонок и пропусков
`date_closed`.

```yaml
project: ny-ltcop
analogs:
  date: 2026-12-08
  queries:
    github:
      - "fxkb-sqzm OR (Long Term Care Ombudsman Program Complaint Detail Report)"
    kaggle:
      - "fxkb-sqzm OR (Long Term Care Ombudsman Program Complaint Detail Report) OR (NY LTCOP)"
    openml:
      - "fxkb-sqzm OR (Long Term Care Ombudsman) OR (NY LTCOP)"
  found:
    - url: https://data.ny.gov/Human-Services/Long-Term-Care-Ombudsman-Program-Complaint-Detail-/fxkb-sqzm
  taken:
    - url: https://data.ny.gov/Human-Services/Long-Term-Care-Ombudsman-Program-Complaint-Detail-/fxkb-sqzm
      reason: >-
        официальная карточка набора NYSOFA подтверждает семантику пропусков
        date_closed (незакрытая в отчётном FFY жалоба), привязку major_code и
        minor_code к классификатору NORS и пост-решенческий характер колонок
        is_verified и disposition_type
  rejected: []
  pitfalls:
    - >-
      официальное описание источника подтверждает, что пустой date_closed
      означает незакрытую в отчётном FFY жалобу, а не отсутствие события
    - >-
      набор опубликован 2026-02-12; опубликованных out-of-time опорных метрик
      и ноутбуков на наборе fxkb-sqzm на GitHub, Kaggle и OpenML не обнаружено
```
