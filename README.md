![UGTU GPT — LLM и Transformer. Архитектуры и обучение нейросетей](.github/assets/ugtu-gpt.svg)

<p align="center">
  <a href="https://github.com/XRedMzK/ugtu-gpt/discussions"><strong>Все обсуждения</strong></a>
  &nbsp; · &nbsp;
  <a href="https://github.com/XRedMzK/ugtu-gpt/discussions/new?category=q-a">Задать вопрос</a>
  &nbsp; · &nbsp;
  <a href="https://github.com/XRedMzK/ugtu-gpt/discussions/new?category=ideas">Предложить идею</a>
  &nbsp; · &nbsp;
  <a href="https://github.com/XRedMzK/ugtu-gpt/discussions/new?category=show-and-tell">Показать результат</a>
</p>

**UGTU GPT** — открытое русскоязычное сообщество о больших языковых моделях (LLM). Здесь мы разбираем Transformer по слоям, создаём собственные нейросети и проверяем, как изменения в архитектуре и обучении влияют на качество модели.

Можно начать с вопроса по одной формуле, показать прототип или рассказать об эксперименте, который дал неожиданный результат.

## Идеи для экспериментов

| Направление | Что проверить | Что почитать |
| :--- | :--- | :--- |
| **Архитектура** | Изменится ли выход декодера для первого токена, если заменить последний? Попробуйте с маской внимания и без неё. | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| **Обучение** | На что потратить одинаковый бюджет вычислений — увеличить число параметров или показать модели больше токенов? | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) |
| **Дообучение** | Как меняется точность на русскоязычных примерах при увеличении ранга адаптера с 8 до 32? | [LoRA](https://arxiv.org/abs/2106.09685) |

## [Hydrogenium TwinDelta · Проверка внимания на 32 слоях](experiments/hydrogenium-twindelta/)

Можно ли обновить одну половину записи и сохранить другую? Для первого прототипа Гидрогениума 9B предложены 24 слоя TwinDelta и 8 полных GQA. При нулевых поправках к гейтам прогноз совпал с Qwen3.5-9B-Base во всех 2 048 проверенных позициях. В отчёте также показано, сколько времени на RTX 5090 заняли полное внимание и отбор токенов в SparQ-GQA.

[Пример на NumPy](experiments/hydrogenium-twindelta/twin_delta.py) · [Результаты](experiments/hydrogenium-twindelta/checks.json) · [Спецификация](experiments/hydrogenium-twindelta/decision.json)

## Как уменьшить KV-кэш в четыре раза?

При генерации текста модель сохраняет ключи и значения предыдущих токенов в **KV-кэше**. Чем длиннее контекст, тем больше памяти занимают эти данные.

В обычном многоголовом внимании (**MHA**) у каждой головы запросов свой набор ключей и значений. В [Grouped-Query Attention (**GQA**)](https://arxiv.org/abs/2305.13245) несколько голов запросов используют общий набор. Сгруппируем восемь голов по четыре.

![В примере с MHA восемь KV-голов занимают 1 ГиБ. С GQA две KV-головы занимают 256 МиБ при тех же восьми головах запросов.](.github/assets/attention.svg)

Для одной последовательности из **8 192 токенов** в модели с **32 слоями** объём кэша снижается с **1 ГиБ до 256 МиБ**. Это расчёт для самих тензоров K и V. Веса модели и рабочая память занимают дополнительное место.

<details>
<summary><strong>Проверить расчёт на Python</strong> · без библиотек и GPU</summary>

Каждая KV-голова хранит для каждого токена два вектора размерности 128. В формате BF16 одно число занимает 2 байта.

```python
def kv_cache_mib(kv_heads, tokens=8192, layers=32, head_dim=128):
    bytes_per_value = 2
    size = 2 * layers * tokens * kv_heads * head_dim * bytes_per_value
    return size / 1024**2

print(kv_cache_mib(8))  # MHA → 1024.0 МиБ
print(kv_cache_mib(2))  # GQA →  256.0 МиБ
```

Попробуйте заменить `tokens=8192` на `tokens=32768`. Сколько памяти займёт GQA по сравнению с исходным вариантом MHA?

</details>

**Вопрос для обсуждения.** Кэш стал вчетверо меньше. Что ещё нужно измерить, чтобы понять, ускорилась ли генерация на вашей видеокарте?

[Обсудить пример →](https://github.com/XRedMzK/ugtu-gpt/discussions/new?category=general&title=GQA%20%D0%B8%20%D1%81%D0%BA%D0%BE%D1%80%D0%BE%D1%81%D1%82%D1%8C%20%D0%B3%D0%B5%D0%BD%D0%B5%D1%80%D0%B0%D1%86%D0%B8%D0%B8)

---

Нашли ошибку в разборе? [Откройте issue](https://github.com/XRedMzK/ugtu-gpt/issues/new). Чтобы добавить свой разбор, отправьте pull request со ссылкой на статью, примером и вопросом для обсуждения.
