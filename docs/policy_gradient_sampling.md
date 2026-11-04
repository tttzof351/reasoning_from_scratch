# Policy gradient: два возможных исхода

Вход $`x\in\lbrace-2,1\rbrace`$ — задача определить знак числа. Возможны два ответа $`y\in\lbrace-1,+1\rbrace`$. Модель с одним общим обучаемым параметром $`\theta\in\mathbb R`$ выдаёт распределение:

```math
p(\theta,x)=
\begin{pmatrix}
\pi_\theta(y=+1\mid x)\\
\pi_\theta(y=-1\mid x)
\end{pmatrix}
=
\begin{pmatrix}
\dfrac{1}{1+e^{-\theta x}}\\[6pt]
1-\dfrac{1}{1+e^{-\theta x}}
\end{pmatrix}.
```

Выход модели — вектор из двух вероятностей в порядке $`(+1,-1)`$; их сумма равна $`1`$.

Проверка зависит от входа и ответа:

```math
r(x,y)=\mathbf1\lbrace y=\mathrm{sign}(x)\rbrace.
```

Считаем оба входа равновероятными. Общая ожидаемая награда:

```math
\begin{aligned}
J(\theta)
&=\frac12\sum_{x\in\lbrace-2,1\rbrace}\sum_{y\in\lbrace-1,+1\rbrace}
\pi_\theta(y\mid x)\,r(x,y)\\
&=\frac12\Biggl[
\frac1{1+e^{2\theta}}\cdot0
+\left(1-\frac1{1+e^{2\theta}}\right)\cdot1\\
&\qquad\quad+
\frac1{1+e^{-\theta}}\cdot1
+\left(1-\frac1{1+e^{-\theta}}\right)\cdot0
\Biggr]\\
&=\frac12\left(\frac1{1+e^{-2\theta}}+\frac1{1+e^{-\theta}}\right).
\end{aligned}
```

Параметр один, поэтому градиент — обычная производная:

```math
\nabla_\theta J(\theta)=\frac{dJ}{d\theta}
=\frac12\left(
\frac{2e^{-2\theta}}{(1+e^{-2\theta})^2}
+\frac{e^{-\theta}}{(1+e^{-\theta})^2}
\right).
```

## Оценки через sampling на Python

Каждый раз равновероятно выбираем вход $`x_i`$, затем ответ $`y_i`$ из распределения модели. Для $`G`$ таких пар:

```math
\widehat J_G=\frac1G\sum_{i=1}^{G}r(x_i,y_i),
\qquad
L_{PG}=-\frac1G\sum_{i=1}^{G}r(x_i,y_i)\log\pi_\theta(y_i\mid x_i).
```

Множитель $`1/2`$ уже учтён частотой выбора входов.
Сравним средний reward с $`J`$, а $`-\nabla_\theta L_{PG}`$ — с точным $`\nabla_\theta J`$.
Вес фиксируем на $`\theta=0.5`$.

Код запускается из корня репозитория и сохраняет график в `docs/images/`.

```python
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def model(theta, x):
    p_plus = 1 / (1 + torch.exp(-theta * x))
    return torch.stack((p_plus, 1 - p_plus), dim=-1)


def reward(x, y):
    return (y == torch.sign(x)).to(torch.float64)


torch.manual_seed(42)
theta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
sizes = torch.logspace(1, 5, 100).round().long().unique().tolist()

# Генерация и проверка: сохраняем входы, ответы и rewards без графа.
with torch.no_grad():
    inputs = torch.tensor([-2., 1.], dtype=torch.float64)
    answers = torch.tensor([1., -1.], dtype=torch.float64)
    x = inputs[torch.randint(2, (sizes[-1],))]
    answer_ids = torch.multinomial(model(theta, x), 1).squeeze(1)
    y = answers[answer_ids]
    rewards = reward(x, y)

    a, b = torch.exp(-2 * theta), torch.exp(-theta)
    exact_j = (0.5 * (1 / (1 + a) + 1 / (1 + b))).item()
    exact_grad = (0.5 * (2 * a / (1 + a)**2 + b / (1 + b)**2)).item()

j_estimates, grad_estimates = [], []
for g in sizes:
    theta.grad = None
    # Повторный forward по сохранённым входам, теперь с графом.
    probs = model(theta, x[:g])
    selected_probs = probs[torch.arange(g), answer_ids[:g]]
    loss = -(rewards[:g] * selected_probs.log()).mean()
    loss.backward()

    j_estimates.append(rewards[:g].mean().item())
    grad_estimates.append(-theta.grad.item())

fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
axes[0].plot(sizes, j_estimates, color="#286A9C", linewidth=1.8,
             label=r"Средний reward $\widehat J_G(\theta=0.5)$")
axes[0].axhline(exact_j, color="#B45309", linestyle="--", linewidth=2,
                label=rf"Точное $J(\theta=0.5) = {exact_j:.6f}$")
axes[0].set_title(r"Оценка ожидаемой награды: $J(0.5)$")
axes[0].set_ylabel("Ожидаемая награда J")

axes[1].plot(sizes, grad_estimates, color="#286A9C", linewidth=1.8,
             label=r"Оценка $-\nabla_\theta L_{PG}(\theta=0.5)$")
axes[1].axhline(exact_grad, color="#B45309", linestyle="--", linewidth=2,
                label=rf"Точный $J'(\theta=0.5) = {exact_grad:.6f}$")
axes[1].set_title(r"Оценка градиента: $\nabla J(0.5)$")
axes[1].set_ylabel("Градиент по θ")

for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("Число пар (x, y), G — логарифмическая шкала")
    ax.grid(alpha=0.2)
    ax.legend()
output = Path("docs/images/policy_gradient_sampling_v2_convergence.svg")
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output)
plt.close(fig)
```

![Сходимость среднего reward к J и оценки градиента к производной J при увеличении G](images/policy_gradient_sampling_v2_convergence.svg)

Слева средний reward приближается к $`J(0.5)\approx0.676759`$, справа оценка градиента — к $`J'(0.5)\approx0.314114`$.

Берём первые $`G`$ пар одной выборки, постепенно увеличивая её размер. Оценки сходятся к точным значениям, но ошибка отдельной выборки не обязана уменьшаться на каждом шаге. Само значение $`L_{PG}`$ не обязано совпадать с $`-J`$; проверяем соответствие градиентов. Обновления веса здесь нет.

[Далее: advantages — учимся на различиях между ответами](advantages.md).
