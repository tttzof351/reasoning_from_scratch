# Policy gradient: как reward превращается в обновление весов

![Генерация и проверка дают фиксированные данные; градиент проходит через повторный forward и взвешенную cross-entropy](images/policy_gradient.svg)

**PG — Policy Gradient, «градиент политики».** Политика здесь — модель, задающая распределение вероятностей ответов. Разберём, как максимизация ожидаемой награды приводит к cross-entropy, взвешенной reward.

## Цель: максимизировать ожидаемый reward

Зафиксируем задачу $`\vec x`$. Модель с параметрами $`\vec\theta`$ генерирует ответ $`\vec y`$, проверяющий код возвращает скаляр $`r(\vec y)`$:

```math
J(\vec\theta)
=\mathbb E_{\vec y\sim\pi_{\vec\theta}(\cdot\mid\vec x)}[r(\vec y)]
=\sum_{\vec y}\pi_{\vec\theta}(\vec y\mid\vec x)\,r(\vec y).
```

Перебрать все возможные ответы на практике невозможно. Можно сгенерировать $`G`$ ответов текущей моделью и оценить ожидаемую награду средним:

```math
\vec y_i\sim\pi_{\vec\theta}(\cdot\mid\vec x),
\qquad
\widehat J=\frac1G\sum_{i=1}^{G}r(\vec y_i).
```

В этой записи больше нет явного множителя $`\pi_{\vec\theta}(\vec y_i\mid\vec x)`$: вероятности уже учтены частотой появления ответов в случайной выборке. Более вероятные ответы в среднем встречаются чаще.

Reward здесь — недифференцируемая проверка дискретного ответа: после sampling награды фиксированы, поэтому их среднее не даёт градиента по весам через `backward()`.

## Откуда берётся logprob

Для любой дифференцируемой функции $`f(x)>0`$: $`\nabla f=f\,\nabla\log f`$

Хотим построить функцию по сгенерированным ответам, чей градиент при текущих весах в среднем по выборкам совпадает с $`\nabla J`$. Для этого перепишем градиент цели с помощью тождества выше:

```math
\begin{aligned}
\nabla_{\vec\theta}J
&=\sum_{\vec y}r(\vec y)\,\nabla_{\vec\theta}\pi_{\vec\theta}(\vec y\mid\vec x)\\
&=\sum_{\vec y}\pi_{\vec\theta}(\vec y\mid\vec x)\,r(\vec y)
\,\nabla_{\vec\theta}\log\pi_{\vec\theta}(\vec y\mid\vec x)\\
&=\mathbb E_{\vec y\sim\pi_{\vec\theta}}
\left[r(\vec y)\,\nabla_{\vec\theta}\log\pi_{\vec\theta}(\vec y\mid\vec x)\right].
\end{aligned}
```

## Какой loss передать в backward

Заменим ожидание средним по $`G`$ ответам текущей модели, где $`r_i=r(\vec y_i)`$:

```math
\nabla_{\vec\theta}J
\approx\frac1G\sum_{i=1}^{G}r_i\,\nabla_{\vec\theta}\log\pi_{\vec\theta}(\vec y_i\mid\vec x)
=-\nabla_{\vec\theta}L_{PG}.
```

Градиент считаем при тех же весах, что использовались для sampling; ответы и rewards при дифференцировании фиксированы.

Оптимизатор минимизирует loss, поэтому максимизации награды соответствует цель $`L_{\text{цель}}=-J`$. Чтобы `backward()` получил оценку её градиента $`-\nabla_{\vec\theta}J`$, на сохранённой выборке строим **вспомогательный loss**:

```math
\begin{aligned}
L_{PG}(\vec\theta)
&=-\frac1G\sum_{i=1}^{G}\mathrm{stopgrad}(r_i)
\log\pi_{\vec\theta}(\vec y_i\mid\vec x)\\
&=-\frac1G\sum_{i=1}^{G}\mathrm{stopgrad}(r_i)
\sum_{t=1}^{T_i}\log\pi_{\vec\theta}(y_{i,t}\mid\vec x,\vec y_{i,\lt t})\\
&=\frac1G\sum_{i=1}^{G}r_i\,\mathrm{CE}_i(\vec\theta).
\end{aligned}
```

Вероятность ответа — произведение условных вероятностей его токенов. Логарифм превращает произведение в сумму, поэтому здесь $`\mathrm{CE}_i`$ — **сумма token-level cross-entropy**, без усреднения по длине:

```math
\mathrm{CE}_i
=-\log\pi_{\vec\theta}(\vec y_i\mid\vec x)
=-\sum_{t=1}^{T_i}\log\pi_{\vec\theta}(y_{i,t}\mid\vec x,\vec y_{i,\lt t}).
```

Каждый токен сохранённого ответа служит целевой меткой для своей позиции; токены промпта в эту сумму не входят.

[Далее: численный пример и сходимость оценок](policy_gradient_sampling.md).
