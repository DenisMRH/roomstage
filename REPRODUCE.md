# Как повторить эксперимент

Команды рассчитаны на Python 3.11. Запускайте их из корня репозитория. Указывайте для каждого запуска новую папку вывода. Флаг `python -O` отключает проверки `assert`, поэтому запускайте Python без него.

## Расчёты на CPU

Для пересчёта метрик хватит файлов из репозитория. Если вы уже создали `.venv` для студии, пропустите первую команду.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-report.txt
python -m unittest discover -s tests
python scripts/check.py
python scripts/summary.py --output-dir work/summary
python -m jupyter nbconvert --execute --to notebook --output-dir work --ExecutePreprocessor.timeout=300 analysis.ipynb
python -m jupyter nbconvert --to html --output-dir work work/analysis.ipynb
```

`check.py` проверяет разбиение по квартирам, веса моделей и расчёт парных интервалов. Сравните `work/summary/test_summary.csv` с [исходной таблицей](results/test_summary.csv). HTML-версия ноутбука появится в `work/analysis.html`.

## Статья

В [RoomStage.pdf](RoomStage.pdf) приведены результаты эксперимента на 100 квартирах. Для сборки [исходника](RoomStage.tex) нужен TeX Live с pdfLaTeX, поддержкой русского языка и шрифтами Tempora, PT Mono и newtxmath. Выполните из корня репозитория

```bash
mkdir -p work/pdf
latexmk -pdf -halt-on-error -outdir=work/pdf RoomStage.tex
```

Готовый файл появится в `work/pdf/RoomStage.pdf`. Иллюстрации LaTeX читает из `gallery/images/`. Числа в статье относятся к исходному эксперименту и при запуске на других данных не обновляются автоматически.

## Данные 3D-FRONT и 3D-FUTURE

Для генерации по [своему фото](README.md#своя-фотография) архивы не нужны. Для обучения получите их по [инструкции поставщика](https://3d-front-future.github.io/3D-FRONT-FUTURE/alibaba_3dfront.html) и проверьте [условия использования](NOTICE.md). Положите шесть архивов в `data/archives`. Имена, размеры и SHA-256 указаны в [archives.json](config/scenes/archives.json). Мы использовали ревизию `e38da7afbe04ac5e561ce8148dcf1ec9f295502e` набора JIAQI-CHEN/3D-Front.

В `config/scenes/*.jsonl.gz` записаны камеры и идентификаторы сцен. Мы выбрали комнаты площадью от 7 до 85 м², где видны стены, пол и основной предмет. Для обучения планировщика сначала взяли по одному виду каждой комнаты, затем добавили другие ракурсы. Для цветных изображений оставили одну камеру на квартиру. Проекции тестовых квартир уже участвовали в предыдущей оценке планировщика. Для обучения и подбора параметров редактора эти квартиры не использовали.

```bash
python3.11 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-data/bin/python scripts/dataset.py --archives data/archives --maps --workers 16 --output-dir data/maps
.venv-data/bin/python scripts/dataset.py --archives data/archives --workers 16 --output-dir data/rgb
```

[dataset.py](scripts/dataset.py) сверяет хеши архивов и передаёт геометрию в [pairs.py](scripts/pairs.py). В каждой паре у пустой комнаты X и комнаты с мебелью Y совпадают камера и освещение. В Y учитываем тени от мебели. Глубину храним в миллиметрах, ноль означает пропуск. При чтении карт через OpenCV каналы идут в порядке «архитектура, группа мебели, главный предмет».

## Обучение на GPU

Мы использовали Linux, A100 с 80 ГиБ памяти, CUDA 12.4, PyTorch 2.5.1 и SDPA. Оставьте каждому процессу одну видимую GPU. Для оценки нужны все [семь моделей](config/bases.json), включая ZoeDepth и SigLIP. Если ранее загружали веса с `--inference`, сохраните эту папку под другим именем перед полной загрузкой.

```bash
python3.11 -m venv .venv-gpu
export P=.venv-gpu/bin/python
"$P" -m pip install -r requirements-gpu.txt
"$P" scripts/fetch.py --output-dir weights
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$P" scripts/placement.py --config config/long.json --data data/maps --output-dir work/long
"$P" scripts/placement.py --config config/warp.json --data data/maps --output-dir work/warp
"$P" scripts/adapter.py cache --data data/rgb --weights weights --batch 3 --output-dir work/cache
for loss in global area; do
  "$P" scripts/adapter.py adapt --config config/$loss.json --data work/cache --weights weights --output-dir work/$loss
done
"$P" scripts/measure.py --split calibration --weights weights --data data/rgb --output-dir work/calibration
"$P" scripts/selection.py candidates --area work/area --full work/global --planner work/long/planner.safetensors --output-dir work/candidates
```

`placement.py` обучает планировщик с обычными ракурсами и с дополнительными сдвигами и изменениями масштаба. [adapter.py](scripts/adapter.py) один раз кодирует пары в VAE. Эти данные используем для двух LoRA. В первом случае усредняем ошибку по всему кадру, во втором считаем её отдельно внутри маски и на фоне. Для каждого адаптера выбираем эпоху с наименьшей ошибкой внутри маски.

## Подбор параметров

Сначала сравниваем адаптеры на 42 квартирах. Ещё на 30 выбираем момент подключения ControlNet и веса карт. Правила выбора заданы в [протоколе](config/protocol.json), код находится в [selection.py](scripts/selection.py).

```bash
"$P" scripts/predict.py --split validation --models work/candidates --config work/candidates/config.json --output-dir work/val
"$P" scripts/measure.py --data data/rgb --weights weights --split validation --runs work/val --modes A0 area5 area10 global5 global10 --output-dir work/val_scores
"$P" scripts/selection.py adapter --metrics work/val_scores/metrics.csv --previous work/candidates/config.json --output-dir work/tuning
"$P" scripts/predict.py --split tune --models work/candidates --config work/tuning/config.json --output-dir work/tune
"$P" scripts/measure.py --data data/rgb --weights weights --split tune --runs work/tune --modes late mid --output-dir work/tune_scores
"$P" scripts/selection.py control --metrics work/tune_scores/metrics.csv --previous work/tuning/config.json --output-dir work/final
```

По умолчанию [predict.py](scripts/predict.py) запускает все режимы конфигурации. Для параллельного расчёта на четырёх GPU добавьте каждому процессу `--shards 4` и его номер `--shard` от 0 до 3. Укажите разные каталоги вывода. После завершения всех частей передайте их в `--runs` скрипту [measure.py](scripts/measure.py).

## Тест на 100 квартирах

Каждый из пяти режимов обрабатывает одну комнату четыре раза. Для запуска с готовыми весами замените параметры моделей в первой команде на `--models models --config config/final.json`. Остальные команды оставьте без изменений.

```bash
"$P" scripts/predict.py --split test --repeats 4 --models work/candidates --config work/final/config.json --output-dir work/test_images
"$P" scripts/measure.py --split test --repeats 4 --raw --runs work/test_images --data data/rgb --weights weights --output-dir work/test_scores
"$P" scripts/summary.py --shards work/test_scores --output-dir work/aggregate
```

Флаг `--raw` сохраняет метрики до возврата исходного фона. Скрипт `summary.py` проверяет, что в основной серии ровно 2 000 попыток. Время на кадр в CSV равно времени генерации партии, делённому на число повторов. Построение маски в него не входит.

## Короткое применение LoRA и выбор по CLIP

В режиме S отключаем LoRA после десятого шага. На 42 квартирах детектор нашёл предмет чаще, чем у A0, а средняя оценка SigLIP оказалась выше, чем у A. По [правилу допуска](config/schedule.json) мы включили S в дополнительное сравнение. Чтобы повторить обе серии с готовыми весами, вместо предыдущего раздела выполните

```bash
"$P" scripts/predict.py --split validation --config config/schedule.json --output-dir work/val_short
"$P" scripts/measure.py --split validation --runs work/val_short --modes S --data data/rgb --weights weights --output-dir work/val_short_scores
"$P" scripts/predict.py --split test --config config/extended.json --repeats 4 --output-dir work/six
"$P" scripts/partition.py --runs work/six --output-dir work/groups
"$P" scripts/measure.py --split test --repeats 4 --raw --runs work/groups/primary --data data/rgb --weights weights --output-dir work/main_scores
"$P" scripts/measure.py --split test --repeats 4 --runs work/groups/schedule --modes S --data data/rgb --weights weights --output-dir work/short_scores
"$P" scripts/summary.py --shards work/main_scores --output-dir work/main
```

[partition.py](scripts/partition.py) отделяет 400 попыток S от основной серии. Для каждой квартиры [rank.py](scripts/rank.py) выбирает один кадр из четырёх A0 и четырёх S. Сравниваем его со средним по тем же восьми вариантам. [Правило выбора](config/rank_protocol.json) мы записали после начала генерации, до расчёта тестовых метрик.

```bash
HF_HUB_OFFLINE=0 "$P" scripts/fetch.py --config config/rank_weights.json --output-dir weights-rank
"$P" scripts/rank.py --weights weights-rank --runs work/six --output-dir work/selection --copy
mkdir -p work/replay/results
cp work/main/test.csv work/replay/results/
cp work/short_scores/metrics.csv work/replay/results/schedule_test.csv
cp work/selection/{choices,candidates}.csv work/replay/results/
"$P" scripts/check.py --supplement --root work/replay --output-dir work/additional
```

## Галерея и сбор оценок

Для сравнения изображений из предыдущего раздела соберите галерею. С флагом `--full` [gallery.py](scripts/gallery.py) создаёт 400 сравнений вместо 15. Галерея показывает JPEG, метрики мы считали по исходным PNG.

```bash
"$P" scripts/gallery.py --runs work/six --metrics work/main/test.csv --schedule work/short_scores/metrics.csv --output-dir work/gallery --blind
```

Для опроса по готовой галерее достаточно окружения CPU. Выполните `python scripts/gallery.py --survey gallery --output-dir work/survey`. Отправьте участникам только папку `work/survey/blind`. При каждой сборке порядок вариантов меняется, поэтому используйте одну копию для всех участников.

Сохраните по одному CSV на участника в папке `votes` и обработайте ответы с ключом той же сборки.

```bash
python scripts/ratings.py --key work/survey/_system/blind_key.json --csv votes/*.csv --output-dir work/ratings
```

Независимые оценки для этого эксперимента мы не собирали.

## Проверка файлов

В [MANIFEST.sha256](MANIFEST.sha256) указаны контрольные суммы файлов репозитория. Для проверки выполните `shasum -a 256 -c MANIFEST.sha256`. В конфигурациях эксперимента сохранились хеши кода на момент обучения и теста. У каждого нового запуска есть свой `_system/manifest.json` с параметрами и статусом.

Побайтовое совпадение PNG зависит от версии Embree, OpenCV, драйверов, типа GPU и числа кадров в партии. [Проверка индексов](results/reproduction.json) и [повторная генерация](results/reload.json) относятся к исходному окружению.
