# IDS с машинным обучением

Учебный прототип системы обнаружения сетевых аномалий. IDS анализирует сохранённые записи PCAP и трафик лабораторного интерфейса в режиме, близком к реальному времени. CICFlowMeter формирует двунаправленные потоки и их признаки. В контейнере признаки оценивают модели и контекстные детекторы, а локальная веб-панель показывает тревоги и статистику обработки.

## Запуск в Docker

Команды выполняются в PowerShell из корня проекта. На Windows нужен запущенный Docker Desktop в режиме Linux-контейнеров. Первая сборка загружает базовые образы и зависимости. Обученные модели и их конфигурации входят в репозиторий.

```powershell
docker --context desktop-linux compose build dashboard
docker --context desktop-linux compose up -d --wait dashboard
```

### Анализ сохранённого трафика

Создайте входную папку, скопируйте в неё разрешённую к обработке запись под именем `traffic.pcap` и выполните анализ. Для записи PCAPNG укажите её имя в `--input`. Для каждого запуска задавайте новый каталог в `--output`.

```powershell
New-Item -ItemType Directory -Force -Path .\docker-data\captures
docker --context desktop-linux compose run --rm analyze --input /captures/traffic.pcap --output /results/analysis-01
```

Откройте веб-панель и выберите прогон `analysis-01`. Тревоги также сохраняются в `docker-data/runs/analysis-01/alerts.csv`. [Открыть веб-панель](http://127.0.0.1:8000/)

Для профиля Windows, использованного на защите, добавьте после пути вывода параметры `--jobs 2 --windows-profile --ipv6-dns --scan-min-ports 64 --botnet-service-context`.

### Анализ живого трафика на Windows

Установите Python 3.11, Wireshark и Npcap. После сборки образа панели соберите обработчик потока. Подставьте номер разрешённого лабораторного интерфейса из списка `dumpcap`.

```powershell
docker --context desktop-linux compose -f compose.yaml -f compose.live.yaml --profile live build live
& "$env:ProgramFiles\Wireshark\dumpcap.exe" -D
$idsInterface = Read-Host 'Номер интерфейса'
py -3.11 .\ids_live_spool.py --interface $idsInterface --duration-seconds 120
```

Windows захватывает пакеты и передаёт закрытые фрагменты каждые 5 секунд. Обработчик Docker сохраняет состояние потоков между фрагментами. Тайм-аут неактивного потока для живого захвата составляет 15 секунд. Это один из факторов задержки тревоги. Имя сеанса для выбора в панели выводится в терминале.

Для демонстрации по готовой записи замените параметры `--interface ... --duration-seconds 120` на `--replay .\docker-data\captures\traffic.pcap`. Можно передать несколько фрагментов в порядке их записи.

```powershell
docker --context desktop-linux compose -f compose.yaml -f compose.live.yaml down
```

## Структура проекта

| Файлы | Назначение |
|---|---|
| `run_ids.py`, `run_live_ids.py` | Анализ записи и потоковая обработка |
| `ids_live_spool.py`, `ids_capture.py`, `stateful_cfm/` | Захват на Windows, передача фрагментов и сборка потоков с сохранением состояния |
| `ids_live_inference.py`, `ids_*_context.py`, `runs/` | Оценка потоков, контекстные признаки, веса и конфигурации |
| `ids_dashboard.py`, `ids_dashboard_data.py`, `dashboard/` | Сервер, данные и веб-интерфейс |
| `preprocess_cicids2017_improved.py`, `train_models.py` | Подготовка данных и сравнение Logistic Regression, Random Forest и LightGBM |
| `tests/` | Автоматические тесты |
| `launcher/` | Исходники дополнительного Windows-лаунчера |

PCAP, исходные датасеты, отчёты и результаты новых прогонов хранятся локально. Для анализа и демонстрации повторное обучение не требуется. Для воспроизведения обучения понадобятся отдельно полученные датасеты.

Готовый `IDS.exe` можно собрать командой `.\launcher\build.ps1`. Лаунчер относится к локальному режиму Windows, в котором Java и CICFlowMeter устанавливаются отдельно. Для демонстрации в Docker лаунчер не требуется.

## Тесты

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Лицензии сторонних компонентов находятся в каталогах [CICFlowMeter](docker/cicflowmeter/LICENSE.txt) и [libinjection](docker/libinjection/COPYING).
