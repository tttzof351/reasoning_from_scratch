# reasoning-from-scratch

Учебный проект по обучению языковых моделей решению математических задач с помощью reinforcement learning (RL). Основан на материалах Sebastian Raschka «Build a Reasoning Model (From Scratch)»: разбираем математику метода и проводим эксперименты на предобученной Qwen3-0.6B-Base с проверяемой наградой за ответ.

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
