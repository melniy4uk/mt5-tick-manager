# MT5 Tick Manager

Python-библиотека и CLI для загрузки исторических тиков MetaTrader 5, хранения в Parquet и подготовки данных для анализа и бэктестинга. Чтение, проверка, экспорт и аналитика работают без терминала.

## Установка

Нужны Python 3.14+ и [uv](https://docs.astral.sh/uv/). Для локальной работы достаточно `uv sync`. Для загрузки на Windows x64 установите терминал MT5, войдите в нужный счёт и выполните в каталоге проекта:

```sh
uv sync --extra mt5
uv run --extra mt5 mt5-ticks --help
```

Если в `.venv` есть инструменты, не указанные в проекте, используйте `uv sync --inexact --extra mt5`, чтобы сохранить их. Далее примеры CLI предполагают активное виртуальное окружение. Без активации добавляйте перед командами `uv run --extra mt5` или `uv run` для локальной работы.

## Быстрый старт

```python
from mt5_tick_manager import TickManager, configure_logging

configure_logging()  # Консоль и logs/mt5_tick_manager.log
manager = TickManager("data/broker-demo")
symbol = "EURUSD"  # Точное имя инструмента на сервере брокера
start, end = "06.01.2025", "07.01.2025"
print("Загружено тиков:", manager.sync(symbol, start, end))
print(manager.last_sync)

# Дальше подключение к MT5 не требуется.
print(manager.history(symbol))
print(manager.ohlcv(symbol, "5min", start, end, price="mid").head())
print(manager.validate(symbol, gap_threshold="30min", calendar="forex"))
```

Время задаётся строками (`"1.2.2025"` — 1 февраля, `"01.02.2025 14:30"`, ISO 8601), `date` или `datetime`. Везде используется UTC, точность — миллисекунда. Дата без времени означает полночь. Начало включается, конец **не включается**: `[start, end)`. Если конец не указан при синхронизации или находится в будущем, он ограничивается текущим временем UTC на момент запуска. Начало в будущем отклоняется.

## Синхронизация

```python
manager.sync("EURUSD", "1.1.2025")                     # До текущего времени
manager.sync("EURUSD", period="7d")                   # Также 30d, 1y и т. д.
manager.sync_month("EURUSD", 2025, 1)
manager.sync_year("EURUSD", 2024)
manager.sync("EURUSD", start, end, chunk_size="6h")
manager.resync("EURUSD", start, end)                  # То же, что sync(..., force=True)
manager.update("EURUSD", recheck_last="2h")          # Заполнить дыры, продлить и перепроверить последние 2 часа
manager.update_all(continue_on_error=True)

results = manager.sync(["EURUSD", "GBPUSD"], period="30d", continue_on_error=True)
for name, result in results.items():
    if isinstance(result, Exception):
        print(name, "ошибка:", result)
    else:
        print(name, result, "тиков")
```

- Укажите либо `start` и необязательный `end`, либо `period`. Годы отсчитываются по календарю. История по умолчанию запрашивается частями по `1D`, не пересекающими границы месяцев. Доступны, например, `1h`, `6h`, `7D`, `1M` (весь оставшийся интервал месяца).
- `sync` одного инструмента возвращает число полученных тиков в запрошенных границах, а не прирост размера файла. Список инструментов обрабатывается последовательно через одно соединение. Результат — словарь; при `continue_on_error=True` в него попадут исключения для неудачных инструментов, иначе первая ошибка прервёт операцию.
- `update` заполняет пропуски от первой известной границы покрытия или первого локального тика и продлевает историю до текущего времени. Для нового инструмента сначала вызовите `sync`. `update_all` обрабатывает все локальные инструменты. При полном покрытии соединение не открывается, если не запрошена перепроверка.
- Успешный пустой ответ сохраняется как проверенный интервал. Покрытие означает успешный запрос, а не гарантию полноты истории брокера. Если брокер дополнил историю или раньше был отмечен будущий период, используйте `force=True`. Для каждой полученной миллисекунды заменяется **вся группа** тиков в исходном порядке, включая одинаковые строки. При отсутствии новых тиков за конкретную миллисекунду старые остаются на месте.
- `last_sync` содержит число тиков в успешно записанных месяцах, число пропущенных месяцев, обновлённых файлов, их суммарный размер, число ошибок, время выполнения и `ticks_per_second`.

## Хранилище и совместимость

Один каталог соответствует одной паре **брокер + сервер**. При первом обращении к MT5 записываются `metadata.json` (без номера счёта и пароля) и `<symbol>/.instrument.json` (размер пункта и точность цены). При несовпадении сервера обновление запрещено. Используйте отдельный `data_dir` для другого сервера. Терминал выбирает запрошенные символы в «Обзоре рынка»; соединение Python закрывается после операции.

**Переход со старых версий:** перед первой записью в каталог без `metadata.json` проверьте происхождение истории и активный сервер. Библиотека выдаст предупреждение и привяжет каталог к текущему серверу. Старые Parquet без покрытия читаются локально, но их интервалы не считаются проверенными. Миграция для чтения не нужна.

Файлы `<data_dir>/<symbol>/YYYY-MM.parquet` разделены по месяцам UTC. Покрытие и тики сохраняются вместе в одном Parquet, включая месяцы без строк. Межпроцессная блокировка инструмента защищает чтение покрытия и запись. Новый файл собирается потоково и атомарно заменяет предыдущий только при успехе. При сбое незавершённый месяц остаётся прежним; уже сохранённые месяцы не откатываются. Повторите запрос для продолжения. Нужен запас места для временного файла.

Поля: `time` (секунды Unix), `time_msc` (миллисекунды Unix), `bid`, `ask`, `last`, `volume`, `flags`, `volume_real`. Время `time_msc` записывается с дельта-кодированием. Не меняйте порядок строк в управляемых файлах сторонними средствами.

## Настройки и логирование

```python
from mt5_tick_manager import TickConfig, TickManager

config = TickConfig(
    data_dir="data/broker-demo",
    chunk_size="1D",
    compression="zstd",
    row_group_size=100_000,
    retries=3,
    retry_delay=1.0,
    lock_timeout=30.0,
    recheck_last=None,
    log_level="INFO",
    log_file="logs/mt5_tick_manager.log",
    progress=True,
)
manager = TickManager(config=config)
```

По умолчанию `data_dir="data"`, `log_file=None`, `progress=False`. Явные аргументы `TickManager(data_dir, progress=...)` приоритетнее конфигурации. `compression` — `zstd`, `snappy`, `gzip`, `brotli`, `lz4` или `None`. `recheck_last` применяется к `update` и `update_all`.

`configure_logging("logs/history.log", level="INFO")` или `TickConfig(log_file=...)` настраивает логгер пакета. Вывод в `stderr` и UTF-8 файл с ротацией по 5 МиБ (3 архивные копии). На `DEBUG` видны отдельные запросы. Корневой логгер не меняется. Повторная настройка заменяет обработчики библиотеки.

Временные ошибки IPC MT5, `TimeoutError` и `ConnectionError` повторяются до `retries` раз с задержками `retry_delay`, `2 * retry_delay` и т. д. Ошибки выбора символа, несовпадение сервера и некорректная схема не маскируются пустыми ответами. Собственные исключения пакета наследуются от `TickManagerError`: `MT5ConnectionError`, `SymbolNotFoundError`, `DataFetchError`, `StorageError`, `ValidationError`. Ошибки стороннего источника, файловой системы и Pandas могут передаваться без преобразования.

Чтобы заменить MT5, передайте `TickManager(data_dir, source=...)`. Метод `fetch(symbol, start, end)` получает UTC `datetime` и возвращает `DataFrame` с полями MT5, пустой `DataFrame` при отсутствии тиков или выбрасывает исключение при ошибке. Для привязки к серверу задайте источнику строковые атрибуты `broker` и `server`. Источник без идентификаторов не может писать в привязанный каталог.

## Локальное чтение

```python
ticks = manager.read_ticks(symbol, start, end, columns=["time_msc", "bid"])
for batch in manager.iter_ticks(symbol, start, end, batch_size=100_000, columns=["time_msc", "bid", "ask"]):
    print(len(batch))

print(manager.last_tick(symbol))                 # Словарь или None
print(manager.last_ticks(symbol, count=1000))    # DataFrame в порядке времени
print(manager.list_symbols())
print(manager.history(symbol).covered_intervals)
```

`read_ticks` загружает результат в память, без границ — всю историю. `iter_ticks` возвращает хронологические пакеты, не загружая всю историю. Несортированные старые файлы при необходимости сортируются на временном диске. `history` возвращает `HistoryInfo`: число тиков, размер Parquet в байтах, первый и последний тик и покрытие. Только при явном `read_ticks(symbol, start, end, auto_sync=True)` недостающие интервалы сначала запрашиваются у источника; `start` обязателен.

## Готовые свечи из MT5

`get_candles` запрашивает свечи у текущего терминала без загрузки тиков и записи на диск. Используйте менеджер со стандартным источником MT5. Для работы без терминала есть `ohlcv`, который строит свечи из локальных тиков.

```python
bars = manager.get_candles("EURUSD", "M5", "1.2.2025", "1.3.2025")
last = manager.get_candles("EURUSD", "1h", count=50)
current = manager.get_candles("EURUSD", "M15", count=1, include_current=True)
```

- С `start` отбираются свечи по **времени открытия** в UTC `[start, end)`. Без `end` — до момента запроса. В диапазон может попасть ещё незакрытая свеча.
- Без дат выдаются последние `count` свечей (по умолчанию 100). По умолчанию пропускается нулевой бар MT5, даже если рынок закрыт. `include_current=True` включает его. Глубина истории ограничена сервером и настройкой терминала «Макс. баров в окне».
- Поддерживаются стандартные обозначения MT5 от `M1` до `MN1` и короткие варианты `5min`, `5m`, `1h`, `1D`, `1w`, `1mo`. `M1` — минута, `MN1` — месяц.
- Результат — DataFrame с индексом `time` в UTC и колонками `open`, `high`, `low`, `close`, `tick_volume`, `spread` (в пунктах), `real_volume`. Границы свечей задаёт брокер, поэтому они могут отличаться от локальной агрегации.

## Аналитика

```python
bars = manager.ohlcv(symbol, "5min", start, end, price="mid")
activity = manager.tick_activity(symbol, "1h", start, end)
spreads = manager.spread_stats(symbol, start, end, group_by="session")
tick_bars = manager.tick_bars(symbol, ticks=100)
ranges = manager.range_bars(symbol, points=50)
trades = manager.volume_bars(symbol, volume=1000)
bricks = manager.renko(symbol, points=100)
```

Для больших выборок указывайте `start` и `end`: аналитика материализует необходимые колонки. Функции доступны и отдельно в `mt5_tick_manager.analytics` для готового `DataFrame`.

- `price`: `bid` (по умолчанию), `ask`, `last` или `mid`. Учитываются только конечные положительные цены, для `mid` нужны обе. Временные свечи индексируются началом периода UTC, пустые свечи пропускаются.
- В тиковых барах учитываются каждые N валидных тиков. Диапазонный бар закрывается при `high - low >= points * point_size`. `point_size` берётся из локальных параметров MT5 или задаётся явно. Для этих баров и OHLCV объём — число тиков.
- `volume_bars` по умолчанию использует `last`, учитывает только торговые флаги MT5 и положительный `volume_real` или `volume`. Сделки не дробятся, превышение порога остаётся в баре. На инструментах без торгового объёма результат может быть пустым. Последний неполный тиковый, диапазонный или объёмный бар сохраняется.
- Renko строится от первой цены, разворот на один кирпич, без теней. При скачке несколько кирпичей получают одну метку времени, накопленное число тиков учитывается у первого. Незавершённые кирпичи не выдаются.
- `tick_activity` считает тики по времени. `spread_stats` считает `ask - bid` для `0 < bid <= ask` в единицах цены: `count`, `min`, `max`, `mean`, `median`, `p95`, `p99`. Группировка: `None`, интервал (`"1h"`, `"1D"`) или `"session"` — условные сессии UTC `asia` 00–08, `europe` 08–16, `america` 16–24, без DST.

## Проверка качества

```python
report = manager.validate(
    symbol, start=start, end=end, gap_threshold="30min", calendar="forex",
    max_spread=0.0005, max_jump=0.005, stale_after="15min", duplicate_threshold=3,
)
print(report)
print(report.missing_intervals, report.gaps, report.edge_gaps)
for issue in report:
    print(issue.file, issue.code, issue.count, issue.detail)
```

`ValidationReport` совместим со списком `ValidationIssue`. Проверяются читаемость, схема, покрытие, порядок и согласованность времени, месяц, значения и спред. Проверка ничего не меняет. Статус `report.status`:

| Статус | Значение |
|---|---|
| `CORRUPTED` | Нельзя прочитать файл, ошибочная схема или метаданные |
| `INVALID_DATA` | Ошибки значений, порядка, покрытия тиков или заданных порогов |
| `POSSIBLE_GAP` | Подозрительная пауза внутри непустого покрытия или на его границе |
| `NOT_SYNCED` | Нет покрытия или оно неполное |
| `EMPTY` | Проверенный диапазон пуст |
| `OK` | Проверки пройдены |

Пустой список замечаний не гарантирует полное покрытие. Задайте `start` и `end`, чтобы обнаружить незапрошенные границы периода. Незапрошенные интервалы не считаются потерями тиков. Порог паузы по умолчанию `1h`. `calendar="forex"` — приближение с воскресенья 22:00 до пятницы 22:00 UTC без праздников и DST. Для своего расписания передайте функцию `calendar(utc_timestamp) -> bool` (шаг проверки — минута).

Дополнительные пороги подбираются под инструмент: `max_spread` и `max_jump` в единицах цены, `stale_after` для неизменных цен, `duplicate_threshold` — допустимое число идентичных тиков. `digits` задаёт точность цены, по умолчанию берётся из параметров инструмента при их наличии. Подозрительные тики не удаляются.

## CLI

```sh
mt5-ticks --data-dir data/broker-demo --progress sync EURUSD GBPUSD --period 7d --continue-on-error
mt5-ticks sync EURUSD --from 01.01.2025 --to 01.02.2025 --chunk-size 6h --force
mt5-ticks update EURUSD
mt5-ticks update --all
mt5-ticks list
mt5-ticks info EURUSD
mt5-ticks validate EURUSD --calendar forex --gap-threshold 30min
mt5-ticks export EURUSD --format csv --from 01.01.2025 --to 01.02.2025 --output ticks.csv
```

Глобальные параметры `--data-dir`, `--log-file`, `--log-level`, `--progress` указываются **до** команды. Если используете нестандартный каталог, указывайте его во всех командах. Логи CLI по умолчанию идут в консоль и `logs/mt5_tick_manager.log`. Без `--output` CSV выводится в `stdout`. Существующий файл заменяется только с `--overwrite`.

Коды завершения: `0` — успех (включая предупреждения о возможных разрывах), `1` — ошибка, частичный сбой, `CORRUPTED` или `INVALID_DATA`, `2` — неправильные аргументы, `130` — прерывание.

## Тесты и замеры

```sh
uv run pytest -q -W error
uv run python benchmark.py --ticks 320000 --seed 42 --repeats 3 --row-group-sizes 10000 50000 100000
```

Бенчмарк использует синтетические тики и временный каталог. Он сравнивает Zstd и Snappy, проверяет точное равенство результатов `iter_ticks` и `pyarrow.dataset` на фильтрованной выборке из трёх колонок. Время и степень сжатия зависят от оборудования и данных.

Обычные тесты не подключаются к терминалу. Для отдельной проверки реального MT5 в авторизованном терминале укажите в окружении `MT5_ALLOW_LIVE=1`, `MT5_LIVE_SYMBOL` и `MT5_LIVE_DATE` (прошедшая дата `YYYY-MM-DD` с торгами в 15:00 UTC). Запустите `uv run --extra mt5 pytest -q -rs tests/test_live_mt5.py`. Будет запрошено пять минут истории во временный каталог. После проверки уберите `MT5_ALLOW_LIVE`, чтобы последующие запуски оставались автономными.
