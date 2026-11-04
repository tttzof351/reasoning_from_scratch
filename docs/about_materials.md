# Материалы и базовая модель reasoning-from-scratch

[Полный курс Sebastian Raschka: Building Reasoning Models](https://magazine.sebastianraschka.com/p/building-reasoning-models).

Фактическая вычитка: 25 октября 2026 года. Код книги рассматривается по версии репозитория Sebastian Raschka [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), commit [`a788466dc85cfe8617b6c0b809ed4ab9084485de`](https://github.com/rasbt/reasoning-from-scratch/tree/a788466dc85cfe8617b6c0b809ed4ab9084485de). Ссылки на код ниже закреплены за этой версией.

**Дополнительные материалы: RL и reasoning**

- [Qwen3 blog post](https://qwen.ai/blog?id=qwen3) — материалы по Qwen3 в блоге компании.
- [Qwen3 Technical Report](https://arxiv.org/pdf/2505.09388) — обучение семейства Qwen3, thinking/non-thinking режимы и перенос способностей в небольшие модели.

## Какую базовую модель использует автор

**Основная стартовая модель — Qwen3-0.6B-Base, примерно 600 млн параметров.** Это предобученная causal language model семейства Qwen3. Автор реализует её архитектуру на PyTorch и загружает готовые веса команды Qwen.

В нашем проекте используется вариант Base:

| Локальные веса | Исходная модель | Назначение |
| --- | --- | --- |
| `assets/qwen3-0.6B-base.pth` | `Qwen/Qwen3-0.6B-Base` | Исходная модель для экспериментов и дальнейшего обучения |


## Где код скачивания и загрузки весов

Команды ниже выполняются из корня репозитория.

В нашем проекте скачивание выполняет [src/download_qwen3_06b_base.py](../src/download_qwen3_06b_base.py):

```bash
uv run src/download_qwen3_06b_base.py
```

Скрипт сохраняет в `assets/` два файла:

| Файл | Назначение |
| --- | --- |
| `qwen3-0.6B-base.pth` | Веса исходной Qwen3-0.6B-Base в формате PyTorch state dict |
| `tokenizer-base.json` | Токенизатор Base-модели |


Загрузку весов выполняет `load_model()` в [src/qwen3_06b.py](../src/qwen3_06b.py): создаёт модель, читает локальный `state_dict` и переносит модель на выбранное устройство.

Проверка inference из командной строки (Bash):

```bash
uv run src/qwen3_06b.py --prompt $'Question: Столица России?\nAnswer:' --max-new-tokens 32
uv run src/qwen3_06b.py --prompt $'Question: What is the capital of France?\nAnswer:' --max-new-tokens 32
```

В Bash запись `$'...'` преобразует `\n` в настоящий перевод строки: модель получает вопрос и префикс `Answer:` на следующей строке.

Для inference обученных моделей передайте checkpoint через `--weights`. Ниже одна и та же задача с промптами, которые использовались при обучении соответствующего варианта:

```bash
# Simple: лучший checkpoint
uv run src/qwen3_06b.py \
  --weights reports/reference_simple/model_best.pth \
  --prompt $'You are a helpful math assistant.\nAnswer the question and write the final result on a new line as:\n\\boxed{ANSWER}\n\nQuestion:\nHalf the value of 3x - 9 is x + 37. What is the value of x?\n\nAnswer:' \
  --max-new-tokens 2048

# Advance: лучший checkpoint, с запросом thinking-блока
uv run src/qwen3_06b.py \
  --weights reports/reference_advance/model_best.pth \
  --prompt $'You are a helpful math assistant.\nWhen solving the problem, first write your reasoning inside <think> and </think> tags.\nThen write the final result on a new line in the exact format:\n\\boxed{ANSWER}\n\nQuestion:\nHalf the value of 3x - 9 is x + 37. What is the value of x?\n\nAnswer:' \
  --max-new-tokens 2048
```

`model_best.pth` выбран по лучшей accuracy на MATH-500; для последнего состояния обучения замените его на `model_last.pth`. Эти файлы находятся в локальном `reports/` и не входят в Git. Скрипт использует greedy decoding и прежний Base-токенизатор; промпт передаётся явно, автоматически из checkpoint он не восстанавливается. В записи Bash `\\boxed` превращается в `\boxed`.

## Какие этапы обучения прошла базовая модель; был ли SFT

**У исходной Qwen3-0.6B-Base стадии SFT нет:** официальная [карточка модели](https://huggingface.co/Qwen/Qwen3-0.6B-Base) помечает её этап как `Training Stage: Pretraining`. Это checkpoint до instruction/reasoning post-training.

Команда Qwen описывает три стадии предобучения семейства Qwen3:

1. **Общее предобучение:** более 30 трлн токенов, контекст 4K, языковые навыки и общие знания.
2. **Предобучение на более насыщенных знаниями данных:** ещё около 5 трлн токенов, повышенная доля STEM, кода и reasoning-задач.
3. **Расширение контекста:** обучение на качественных длинных последовательностях до контекста 32K.

Данные включают веб-тексты, документы и синтетические математические и программные материалы. Наличие question-answer и reasoning-текстов в pretraining-корпусе не означает отдельную стадию SFT. Эти сведения описывают общий pipeline семейства; это не опубликованный полный журнал обучения конкретного checkpoint. Источник: [Qwen3 — Pre-training](https://qwenlm.github.io/blog/qwen3/#pre-training).

**Что добавляет сам Raschka:**

- В [главе 6](https://github.com/rasbt/reasoning-from-scratch/blob/a788466dc85cfe8617b6c0b809ed4ab9084485de/ch06/01_main-chapter-code/ch06_main.ipynb) обучение RLVR/GRPO начинается непосредственно с Base, без предварительного SFT в этом эксперименте. Глава 7 развивает методы GRPO.
- В [главе 8](https://github.com/rasbt/reasoning-from-scratch/blob/a788466dc85cfe8617b6c0b809ed4ab9084485de/ch08/01_main-chapter-code/ch08_main.ipynb) снова загружается Base и выполняется дистилляция на текстах учителя через cross-entropy. Автор прямо объясняет, что это SFT на синтетических данных.

## Быстрый запуск

Команды выполняются из корня проекта; окружение — Python 3.12 и uv.

```bash
# Установка зависимостей
uv sync

# Веса Base, токенизатор и MATH → assets/
uv run src/download_qwen3_06b_base.py
uv run src/download_math_dataset.py

# Примеры токенизации
uv run src/tokenizer.py

# Inference (синтаксис Bash)
uv run src/qwen3_06b.py --prompt $'Question: What is the capital of France?\nAnswer:' --max-new-tokens 32

# Полная оценка исходной модели на MATH-500
uv run python -m src.verify_math_500 --limit 500

# RL: простой алгоритм или clipping + thinking reward
uv run python -m src.train_rl_simple --steps 50 --eval-before
uv run python -m src.train_rl_advance --steps 50 --eval-before --clip-eps 0.2

# Тесты
uv run python -m unittest discover -s tests -q
```

Для короткой проверки verifier используйте `--limit 10`. Результаты обучения
сохраняются в `reports/`: JSON-логи, `training.png`, `model_best.pth` и
`model_last.pth`. Eval и сохранение last по умолчанию каждые 5 задач.
Параметры каждого скрипта доступны через `--help` (кроме демонстрации токенизатора).
