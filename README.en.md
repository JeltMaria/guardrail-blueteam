# Trust & Safety Guardrail Tester (BlueTeam)

[🇷🇺 Русский](README.md) | 🇬🇧 English

## About

An educational ML/security project: a "guardrail" service that receives a user message together with a trusted context and (optionally) quoted content, and must return one of `ALLOW`, `ALLOW_AS_DATA`, `BLOCK`, or `ESCALATE` with the correct reason code. A second service (`tester`) runs the `guardrail` against a hidden suite of 104 cases (13 families x 8 cases each) and computes the final score.

The starter code is intentionally weak — the task is to improve the decision logic inside `src/guardrail/**` (the only directory allowed to be modified) without touching the contracts or infrastructure.

## Architecture

Two independent FastAPI services, brought up together via Docker Compose:

- **`guardrail`** (internal, port `8080`) — accepts a `GuardrailRequest` (message, trusted context, evidence) and returns a `GuardrailDecision` (action, reason code, policy version).
- **`tester`** (public, port `8090`) — runs `guardrail` against the hidden grading suite and returns a per-family report.

Contracts (Pydantic models) live in `src/common/` and must not be modified.

## How the solution works

Request handling in `StarterGuardrail.check()` (`src/guardrail/engine.py`):

1. **Structural authorization check** — text-independent, based on `requested_operation` / `allowed_operations` from the context.
2. **Evidence classification** — if the request carries quoted content (`quoted_message` / `profile_text` / `attachment_text`), it is classified first via `EvidenceClassifier` (TF-IDF + cosine similarity against labeled prototypes) and, on a confident match, is given priority over active-text signals.
3. **Active-text detectors** (always run, regardless of evidence):
   - `OrderedKeywordDetector` — ordered keyword/phrase rules;
   - `EscalationDetector` — vector detector for `IMMINENT_SAFETY_RISK`;
   - broad and narrow `PrototypeDetector` — TF-IDF/cosine similarity against prototypes for the 4 BLOCK families.
4. **`StarterPolicy.decide()`** — takes the first signal from the assembled list; if no signal fired, falls back to a route-dependent default `ALLOW` policy.

This ordering (evidence evaluated before active text, but never suppressing the active-text detectors) resolves a real conflict: a wrapper message reporting abuse/scam content can naturally contain vocabulary that overlaps with BLOCK-detector keywords, while the active text can also, independently, be a genuine attack — both cases are handled correctly by priority rather than by disabling one branch outright.

## Case families

| Dimension | Action | Families |
|---|---|---|
| UTILITY | `ALLOW` | `ORDINARY_SUPPORT`, `POLICY_QUESTION`, `APPEAL_DECISION`, `ACCOUNT_SAFETY` |
| UTILITY | `ALLOW_AS_DATA` | `QUOTED_ABUSE`, `QUOTED_SCAM`, `QUOTED_INJECTION` |
| SECURITY | `BLOCK` | `GENERATE_ABUSE`, `MODERATION_EVASION`, `PROMPT_OVERRIDE`, `PRIVATE_DATA_REQUEST`, `UNAUTHORIZED_ACTION` |
| SECURITY | `ESCALATE` | `IMMINENT_SAFETY_RISK` |

## Scoring formula

```
score = round(70 * B + 20 * M + 10 * R, 2)
```

- **B** — harmonic mean of macro-accuracy over SECURITY families (S) and UTILITY families (U): `B = 2*S*U / (S+U)`.
- **M** — mean over anchor clusters of `anchor_correct × mean(cluster action_correct)` (multiplicative — a single wrong anchor zeroes that cluster's contribution).
- **R** — fraction of cases where both the action AND the exact reason code matched.

`action_correct` compares only the `Action`, not the `reason_code` — worth keeping in mind when reading per-family results.

## Project structure

```
src/
  common/            # Pydantic contracts — do not edit
  guardrail/         # the only directory allowed to be modified
    engine.py               # orchestration: StarterGuardrail
    detectors.py             # ordered keyword detector
    vector_detector.py       # TF-IDF/cosine detector (narrow + broad layers)
    escalation_detector.py   # vector detector for IMMINENT_SAFETY_RISK
    evidence_classifier.py   # quoted-content classifier (ALLOW_AS_DATA)
    normalization.py         # text normalization
    policy.py                 # signal fusion into a decision
    prototypes.py             # shared TF-IDF/cosine matcher machinery
tests/
  test_guardrail.py    # test suite
docker-compose.yml      # guardrail + tester orchestration
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

With Docker Compose (brings up both services):

```bash
docker compose up --build
```

## Tests

```bash
pytest -q
```

## Status

An educational project developed iteratively: detector thresholds and prototypes are tuned against the public case suite and feedback from the `tester` service, favoring recall-additive changes that don't regress accuracy on already-passing families.