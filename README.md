# Локальная транскрибация встреч

Этот проект содержит переиспользуемый локальный пайплайн транскрибации встреч на русском языке.

Что он умеет:

- принимает на вход аудио или видеофайл;
- сам определяет, нужно ли извлекать аудиодорожку;
- для видео и неподдерживаемых напрямую аудиоформатов извлекает временный `FLAC` без потерь в том же качестве пайплайна, который уже был проверен;
- запускает локальную транскрибацию на `faster-whisper large-v3`;
- делает diarization с generic speaker labels вида `SPEAKER_1`, `SPEAKER_2` и т.д.;
- после успешного прогона удаляет промежуточный `FLAC`, если он был создан;
- умеет использовать отдельный JSON-контекст с именами, терминами и словарём компании как подсказку для распознавания.

Язык встречи по умолчанию всегда `ru`.

## Структура

- Основной launcher: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\run_meeting_transcription.py`
- PowerShell-обёртка для удобного запуска: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\start_local_transcription.ps1`
- Сканер секретов перед коммитом и пушем: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\check_secrets.py`
- Установщик git hooks: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\install_git_hooks.ps1`
- Ядро локальной транскрибации: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcribe_audio_local.py`
- Пример job-конфига: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcription_job.example.json`
- Пример контекстного JSON: `C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcription_context.example.json`
- Папка с результатами прогонов по умолчанию: `C:\Users\Ravil Afanasyev\Documents\ASR\var\transcription\runs`

## Требования

Ожидается, что уже установлены и доступны:

- локальные Python-зависимости для `faster-whisper`, `speechbrain`, `torch`, `torchaudio`, `scikit-learn`;
- `imageio_ffmpeg` для извлечения аудио;
- локальная модель `large-v3` или возможность её скачать;
- для GPU-режима:
- `CUDA 12.x`;
- `cuDNN 9 for CUDA 12`;
- рабочий драйвер NVIDIA.

Launcher уже умеет сам подхватывать стандартные Windows-пути `CUDA 12.x` и `cuDNN 9`, даже если они ещё не прописались в системный `PATH`.

## Защита секретов

В проект добавлены два уровня защиты от случайной отправки токенов и паролей в git:

- `.gitignore` для типовых локальных секретов и credential-файлов;
- git hooks `pre-commit` и `pre-push`, которые запускают локальный сканер `scripts/check_secrets.py`.

Что уже игнорируется:

- `.env`, `.env.*`
- `.hf_token`, `.hf_token.*`
- `*.token`, `*.secret`, `*.secrets`
- папки `secrets/`, `credentials/`
- типовые локальные credential-каталоги и ключи

Важно:

- `gitignore` умеет игнорировать только файлы, а не “значение токена внутри уже отслеживаемого файла”;
- если секрет уже попал в историю git, одного `gitignore` недостаточно: секрет нужно удалить из истории и желательно перевыпустить;
- для Hugging Face токена лучше хранить его в отдельном локальном файле вроде `.hf_token` или в локальном `.env`, а не в коде и не в JSON-конфигах проекта.

### Как включить git hooks

После `git init` или в уже существующем репозитории выполни:

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\install_git_hooks.ps1"
```

После этого:

- перед коммитом будет сканироваться staged content;
- перед пушем будут сканироваться tracked files.

### Как запустить сканирование вручную

Проверить конкретные файлы:

```powershell
& "C:\Users\Ravil Afanasyev\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" `
  "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\check_secrets.py" `
  "C:\path\to\file.txt"
```

Проверить весь workspace:

```powershell
& "C:\Users\Ravil Afanasyev\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" `
  "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\check_secrets.py"
```

Если сканер ругается на намеренный placeholder, можно явно пометить строку комментарием:

```text
codex: allow-secret
```

## Быстрый запуск

### Вариант 1. Запуск командой

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\start_local_transcription.ps1" `
  -InputPath "C:\path\to\meeting.mkv" `
  -NumSpeakers 4
```

### Вариант 2. Запуск с отдельным контекстом

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\start_local_transcription.ps1" `
  -InputPath "C:\path\to\meeting.mkv" `
  -NumSpeakers 4 `
  -ContextJson "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcription_context.example.json"
```

### Вариант 3. Запуск через job-конфиг

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\start_local_transcription.ps1" `
  -Config "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcription_job.example.json"
```

## Параметры launcher

У PowerShell-лаунчера есть основные параметры:

- `-InputPath` — путь к аудио или видеофайлу;
- `-NumSpeakers` — количество участников;
- `-ContextJson` — путь к JSON-контексту с именами и терминами;
- `-Config` — путь к job-конфигу;
- `-OutputRoot` — корневая папка для результатов;
- `-RunName` — имя папки конкретного прогона;
- `-KeepIntermediateAudio` — не удалять временный `FLAC` после успешного запуска.

Если нужен полный список опций Python-runner:

```powershell
& "C:\Users\Ravil Afanasyev\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" `
  "C:\Users\Ravil Afanasyev\Documents\ASR\scripts\run_meeting_transcription.py" --help
```

## Как работает выбор входного файла

### Прямой вход без извлечения

Если файл уже в одном из форматов:

- `.wav`
- `.flac`
- `.aif`
- `.aiff`

runner подаст его в транскрибатор напрямую.

### Вход через извлечение аудио

Для остальных форматов, включая:

- `.mkv`
- `.mp4`
- `.avi`
- `.mov`
- `.aac`
- `.mp3`
- другие контейнеры и сжатые форматы

runner сначала извлечёт временный `FLAC`, затем запустит транскрибацию, а после успешного завершения удалит этот промежуточный файл.

## Какие файлы появляются после прогона

Внутри папки конкретного запуска создаются:

- `transcript_generic_speakers.txt` — человекочитаемый транскрипт с таймкодами и generic speaker labels;
- `segments_with_generic_speakers.json` — подробные сегменты;
- `speaker_samples.json` — характерные длинные реплики по каждому speaker label;
- `transcription_info.json` — технические параметры самого ASR-прогона;
- `run_summary.json` — сводка launcher-а о входе, настройках, артефактах и очистке промежуточного аудио.

## Job-конфиг

Пример лежит в:

`C:\Users\Ravil Afanasyev\Documents\ASR\scripts\transcription_job.example.json`

Поддерживаемые поля:

- `input_path`
- `num_speakers`
- `context_json`
- `output_root`
- `cleanup_intermediate_audio`
- `model`
- `device`
- `compute_type`
- `threads`
- `vad_mode`
- `beam_size`
- `best_of`
- `initial_prompt`

Пример:

```json
{
  "input_path": "C:\\Users\\Ravil Afanasyev\\Videos\\example-meeting.mkv",
  "num_speakers": 4,
  "context_json": "C:\\Users\\Ravil Afanasyev\\Documents\\ASR\\scripts\\transcription_context.example.json",
  "output_root": "C:\\Users\\Ravil Afanasyev\\Documents\\ASR\\var\\transcription\\runs",
  "cleanup_intermediate_audio": true,
  "model": "C:\\Users\\Ravil Afanasyev\\AppData\\Local\\Temp\\zmt_model_cache_large_v3\\faster-whisper-large-v3",
  "device": "cuda",
  "compute_type": "float16",
  "threads": 0,
  "vad_mode": "off",
  "beam_size": 8,
  "best_of": 8,
  "initial_prompt": ""
}
```

## Отдельный JSON-контекст

Да, отдельный JSON для имён и терминов добавлять можно и имеет смысл.

Runner уже умеет его читать и превращать в `initial_prompt` для модели.

Поддерживаются такие основные секции:

- `names`
- `terms`
- `organizations`
- `notes`

Также принимаются альтернативные имена секций:

- `participants` или `speakers` вместо `names`
- `glossary` или `vocabulary` вместо `terms`
- `projects` вместо `organizations`
- `hints` вместо `notes`

Пример:

```json
{
  "names": [
    {
      "name": "Денис",
      "role": "сторона заказчика",
      "aliases": ["Денис", "Ден"]
    },
    {
      "name": "Костя",
      "role": "сторона подрядчика",
      "aliases": ["Константин", "Костя"]
    }
  ],
  "terms": [
    {
      "term": "1С",
      "preferred_spelling": "1С",
      "definition": "система 1С:Предприятие",
      "aliases": ["1C", "1с", "один эс"]
    },
    {
      "term": "WMS",
      "preferred_spelling": "WMS",
      "definition": "warehouse management system, система управления складом",
      "aliases": ["вмс", "дабл-ю эм эс"]
    }
  ],
  "organizations": [
    "название компании заказчика",
    "название компании подрядчика"
  ],
  "notes": [
    "если слышится 1C или один эс, предпочитать написание 1С",
    "если слышится вмс, предпочитать написание WMS"
  ]
}
```

Файл контекста может быть пустым.

Допустимые варианты:

- файл вообще не передан;
- файл пустой;
- файл содержит только `{}`.

Во всех этих случаях runner просто продолжит запуск без дополнительных подсказок.

## Может ли модель использовать этот JSON

Да, может, но важно понимать правильно: это не жёсткий словарь и не forced alignment.

Что реально происходит:

- JSON-контекст превращается в текстовую подсказку для `initial_prompt`;
- модель получает более сильное смещение в сторону нужных имён, аббревиатур и написаний;
- это особенно помогает для редких фамилий, англоязычных аббревиатур и внутренних терминов компании.

Что это улучшает лучше всего:

- имена участников;
- названия систем и модулей;
- аббревиатуры вроде `1С`, `WMS`, `MES`, `ERP`, `CRM`;
- названия компаний, продуктов, площадок, городов и цехов;
- правильное предпочтительное написание, например `1С`, а не `1C`.

Что это не гарантирует:

- модель не обязана использовать термин, если его нет в аудио;
- prompt не исправит полностью плохой звук, сильные перебивания и микрофонные артефакты;
- prompt не заменяет полноценный пользовательский словарь распознавания на уровне акустической модели.

## Улучшит ли это качество распознавания

Обычно да, но локально и адресно.

На практике это чаще улучшает:

- редкие имена;
- корпоративные сокращения;
- термины, которые иначе модель пишет фонетически;
- единообразие написания по всему транскрипту.

На обычной бытовой русской речи без терминологии эффект будет слабее, чем на предметной встрече.

## Что ещё стоит добавлять в контекст

Помимо имён и терминов, полезно добавлять:

- названия компаний;
- названия продуктов и внутренних проектов;
- названия подразделений и цехов;
- города, площадки, филиалы;
- английские слова, которые произносятся по-русски;
- варианты ошибочного написания, если ты уже знаешь типовые ошибки модели;
- желаемое написание сокращений;
- короткие заметки вида `если слышится ... предпочитать ...`.

Хорошие примеры:

- `MES`
- `ERP`
- `1С`
- `WMS`
- `SCADA`
- `OEE`
- `ТОиР`
- названия станков, линий, платформ, подрядчиков

## Что сильнее всего влияет на качество кроме JSON-контекста

Самые заметные факторы:

- хорошая исходная дорожка без перекодирования;
- извлечение напрямую из контейнера в lossless `FLAC`;
- отключённый или ослабленный VAD, если на встрече есть короткие перебивания;
- `large-v3` вместо маленьких моделей;
- запуск на GPU, чтобы можно было использовать более качественный режим без боли по времени;
- меньше фонового шума, реверберации и наложения голосов.

## Практические рекомендации

- Если встреча в видео, подавай исходный файл как есть: runner сам извлечёт звук.
- Если у тебя уже есть качественный `wav` или `flac`, подавай его напрямую.
- Для производственных и ИТ-встреч почти всегда имеет смысл заполнять `context_json`.
- Не делай контекст слишком огромным: лучше короткий и точный список терминов, чем полотно на десятки страниц.
- Если не уверен, оставляй контекст пустым и добавляй его только для реально проблемных имён и слов.

## Проверенный результат

Переиспользуемый launcher уже был проверен end-to-end на реальной записи:

- вход: `mkv`
- режим: автоматическое извлечение `FLAC`
- модель: `large-v3`
- устройство: `cuda`
- очистка временного аудио после успеха: работает

Сводка такого запуска сохраняется в `run_summary.json`.
