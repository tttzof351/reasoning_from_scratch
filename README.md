# reasoning-from-scratch

Учебный проект по обучению языковых моделей решению математических задач с помощью reinforcement learning (RL). Основан на материалах Sebastian Raschka «Build a Reasoning Model (From Scratch)»: разбираем математику метода и проводим эксперименты на предобученной Qwen3-0.6B-Base с проверяемой наградой за ответ.

## Что такое Reasoning Models?

**Reasoning Models** — это языковые модели, специально обученные рассуждать в несколько шагов, прежде чем дать итоговый ответ. Генерация промежуточных шагов требует дополнительных вычислений во время вывода (*inference*) и может повысить точность на сложных задачах.

Для современных Reasoning Models характерно разделение токенов рассуждения (*reasoning tokens*) и токенов итогового ответа (*final answer tokens*). В одном из распространённых форматов модель генерирует промежуточные шаги решения внутри блока `<think>...</think>`, а итоговый ответ — после закрывающего тега `</think>`.

Для задач, где правильность ответа можно проверить автоматически, часто применяют **RLVR** (*Reinforcement Learning with Verifiable Rewards*) — обучение с подкреплением на основе проверяемых наград. В нашем проекте программа сравнивает ответ модели с эталонным, а алгоритм **GRPO** использует полученные награды для обновления весов модели.

## Что известно об обучении закрытых моделей?

Интерес к reasoning-моделям во многом связан с их успехами в математике и программировании. [OpenAI](https://openai.com/index/learning-to-reason-with-llms/), [Anthropic](https://www.anthropic.com/system-cards) и [Google DeepMind](https://deepmind.google/models/model-cards/) публикуют пресс-релизы, карточки моделей и результаты тестов. Этих материалов недостаточно, чтобы независимо проверить, как именно обучали закрытые модели.

![Открытость материалов об обучении моделей. Книги и блоги, открытые проекты Ai2 и Open Athena, открытые веса DeepSeek, Z.AI и Mistral и закрытые разработки OpenAI, Anthropic и Google](docs/images/reasoning_openness.svg)

В открытых проектах [Olmo 3 от Ai2](https://allenai.org/blog/olmo3) и [Marin от Open Athena и Стэнфордского университета](https://openathena.ai/blog/post-training-in-the-open/) можно изучить код и данные обучения.

## Вводные материалы

- [Материалы и базовая модель](docs/about_materials.md)
- [Данные MATH и оценка модели](docs/about_math_dataset.md)
- [История reasoning LLM (2021–2026)](docs/history.md)

## Описание RL-метода

- [Cross-entropy: предсказание следующего токена](docs/cross_entropy.md)
- [Взвешиваем cross-entropy бинарным reward](docs/weighted_cross_entropy.md)
- [Policy gradient: как reward превращается в обновление весов](docs/policy_gradient.md)
- [Policy gradient: два возможных исхода и сходимость оценок](docs/policy_gradient_sampling.md)
- [Advantages: учимся на различиях между ответами](docs/advantages.md)
- [Policy gradient с advantages](docs/policy_gradient_advantages.md)
- [Importance Sampling](docs/importance_sampling.md)
- [От policy gradient к GRPO](docs/grpo.md)
- [GRPO: открытые вопросы и варианты алгоритма](docs/open_questions.md)

## Эксперименты

- [Наши RL-эксперименты: simple, advance и масштабирование GRPO](docs/out_experiments.md)
- [Результаты экспериментов](docs/results.md)
