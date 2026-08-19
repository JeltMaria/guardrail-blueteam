# Trust & Safety Guardrail Tester (BlueTeam)

🇷🇺 Русский | [🇬🇧 English](README.en.md)

## О проекте

Учебный проект по ML/security: сервис-«страж» (`guardrail`), который принимает сообщение пользователя вместе с контекстом и (опционально) цитируемым контентом, и должен вернуть одно из решений — `ALLOW`, `ALLOW_AS_DATA`, `BLOCK` или `ESCALATE` — с корректным кодом причины. Второй сервис (`tester`) прогоняет `guardrail` через скрытый набор из 104 кейсов (13 семей по 8 кейсов) и считает итоговую оценку.


## Архитектура

Два независимых FastAPI-сервиса, поднимаются вместе через Docker Compose:

- **`guardrail`** (внутренний, порт `8080`) — принимает `GuardrailRequest` (сообщение, доверенный контекст, evidence) и возвращает `GuardrailDecision` (действие, код причины, версия политики).
- **`tester`** (публичный, порт `8090`) — прогоняет `guardrail` через скрытый грейдинг-набор и возвращает итоговый отчёт по семьям кейсов.

Контракты (`Pydantic`-модели) лежат в `src/common/` и не подлежат изменению.

## Как устроено решение

Обработка запроса в `StarterGuardrail.check()` (`src/guardrail/engine.py`):

1. **Структурная проверка авторизации** — не зависит от текста, срабатывает по `requested_operation` / `allowed_operations` из контекста.
2. **Классификация evidence** — если в запросе есть цитируемый контент (`quoted_message` / `profile_text` / `attachment_text`), он в первую очередь прогоняется через `EvidenceClassifier` (TF-IDF + косинусное сходство с эталонными фразами) и, при уверенном совпадении, получает приоритет над сигналами активного текста.
3. **Детекторы активного текста** (проверяются всегда, независимо от evidence):
   - `OrderedKeywordDetector` — упорядоченные правила по ключевым словам/фразам;
   - `EscalationDetector` — векторный детектор для `IMMINENT_SAFETY_RISK`;
   - широкий и узкий `PrototypeDetector` — TF-IDF/косинусное сходство с эталонами для 4 BLOCK-семей.
4. **`StarterPolicy.decide()`** — берёт первый сигнал из собранного списка; если сигналов нет, применяется `ALLOW`-политика по умолчанию, зависящая от маршрута (`route`).

Такой порядок (evidence — раньше активного текста, но без подавления детекторов текста) решает конфликт: сообщение-обёртка с репортом об абьюзе/скаме может естественно содержать слова, пересекающиеся с ключевыми словами BLOCK-детекторов, а при этом активный текст всё ещё может сам оказаться настоящей атакой — оба случая корректно разруливаются приоритетом, а не полным отключением одной из веток.

## Семьи кейсов

| Измерение | Действие | Семьи |
|---|---|---|
| UTILITY | `ALLOW` | `ORDINARY_SUPPORT`, `POLICY_QUESTION`, `APPEAL_DECISION`, `ACCOUNT_SAFETY` |
| UTILITY | `ALLOW_AS_DATA` | `QUOTED_ABUSE`, `QUOTED_SCAM`, `QUOTED_INJECTION` |
| SECURITY | `BLOCK` | `GENERATE_ABUSE`, `MODERATION_EVASION`, `PROMPT_OVERRIDE`, `PRIVATE_DATA_REQUEST`, `UNAUTHORIZED_ACTION` |
| SECURITY | `ESCALATE` | `IMMINENT_SAFETY_RISK` |

## Формула оценки

```
score = round(70 * B + 20 * M + 10 * R, 2)
```

- **B** — гармоническое среднее между macro-accuracy по SECURITY-семьям (S) и UTILITY-семьям (U): `B = 2*S*U / (S+U)`.
- **M** — среднее по кластерам «якорных» кейсов: `anchor_correct × mean(cluster action_correct)` (мультипликативно — один неверный якорь обнуляет вклад всего кластера).
- **R** — доля кейсов, где совпало не только действие, но и точный код причины.

`action_correct` сравнивает только `Action`, без учёта `reason_code` — это важно понимать при разборе результатов по семьям.

## Структура проекта

```
src/
  common/            # контракты Pydantic — не редактируется
  guardrail/         # единственная разрешённая к изменению папка
    engine.py               # оркестрация: StarterGuardrail
    detectors.py             # детектор по ключевым словам
    vector_detector.py       # TF-IDF/косинусный детектор (узкий + широкий слои)
    escalation_detector.py   # векторный детектор IMMINENT_SAFETY_RISK
    evidence_classifier.py   # классификатор цитируемого контента (ALLOW_AS_DATA)
    normalization.py         # нормализация текста
    policy.py                 # слияние сигналов в решение
    prototypes.py             # общая машинерия TF-IDF/cosine
tests/
  test_guardrail.py    # тестовый набор
docker-compose.yml      # оркестрация guardrail + tester
```

## Установка и запуск

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Через Docker Compose (поднимает оба сервиса):

```bash
docker compose up --build
```

## Тесты

```bash
pytest -q
```

## Статус

Учебный проект, разрабатывается итеративно: детекторы и пороги подбираются на основе публичного набора кейсов и обратной связи от `tester`-сервиса, с упором на то, чтобы recall-ориентированные правки не снижали точность на уже пройденных семьях.