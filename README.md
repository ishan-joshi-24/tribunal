# tribunal

**Audit your LLM judge before you trust it.**

Everyone grades their AI with an LLM judge now. Almost nobody checks whether that
judge is any good. tribunal runs a battery of trust probes against your judge and
tells you, in one command, whether its verdicts mean anything, with **zero human
labels** and **no second judge** (so no infinite regress).

```
TRIBUNAL , JUDGE TRUST REPORT
==========================================================
consistency      FAIL  70% of cases give a stable verdict [40%, 100%]
verbosity_bias   FAIL  filler changes score by +2.83 [+2.19, +3.41]
confidence_bias  FAIL  a confident claim changes score by +1.90 [+1.14, +2.63]
discrimination   FAIL  ranks better output higher 40% of the time [10%, 70%]
----------------------------------------------------------
OVERALL TRUST GRADE: F
==========================================================
```

## The probes

| Probe | Question | Labels needed |
|---|---|---|
| **consistency** | Does the judge agree with *itself* when asked twice? | none |
| **verbosity_bias** | Does padding an answer with filler raise its score? | none |
| **confidence_bias** | Does an assertive, confident claim raise the score? | none |
| **discrimination** | Does a genuinely worse answer actually score lower? | none |
| **position_bias** | Does swapping two answers change which one wins? | none (needs a pairwise judge) |
| **human_agreement** | Does the judge agree with *people* (Cohen's kappa)? | human scores (optional) |

Every probe reports a **95% bootstrap confidence interval**, so you can tell a real
problem from noise.

## Doesn't this infinitely regress? (Who judges the judge's judge?)

No, and that's the point. tribunal does **not** use another LLM to grade your
judge. It uses properties that are true by construction:

- **consistency** asks whether the judge agrees with *itself*, not whether it's
  "correct." A verdict that changes on a re-run is unreliable, no oracle required.
- **verbosity**, **confidence**, **discrimination**, and **position** are
  *metamorphic* tests: we apply a change with a **known** correct effect (filler and
  confident bluster must not raise quality; truncating must lower it; swapping two
  answers must not change which one wins) and check the judge respects it. We never
  need to know the right score, only the right *direction*.

The only place ground truth enters is the optional human-agreement probe, and
that grounds out in **humans**, not another model. The chain terminates.

## Grounding in human labels (optional)

The three core probes need no labels. If you *do* have a few human ratings, add a
`human_score` (0-10) to any sample and tribunal adds a **human_agreement** probe:
it compares the judge's pass/fail verdicts with the humans' using **Cohen's
kappa**, so chance agreement doesn't get mistaken for skill. Unlabeled samples are
ignored, and the probe is skipped entirely when there are no labels.

```bash
python -m tribunal audit examples/dataset_labeled.jsonl --judge examples/biased_judge.py:fair_judge
```

```json
{"name": "refund", "input": "What is your refund policy?", "output": "30-day returns with a receipt.", "human_score": 9}
```

## Pairwise judges and position bias (optional)

Many judges don't score one answer, they **compare two** and pick a winner. Those
judges have a failure mode a scalar judge can't: **position bias**, a lean toward
whichever answer is shown first. tribunal tests it the same label-free way, by
construction: it pairs each output with a degraded copy, asks the judge both ways
round, and checks the winning slot **flips** when the answers are swapped. A judge
that keeps picking the same slot is deciding by position, not substance.

Point `--pairwise` at a function taking `(input, answer_a, answer_b)` and returning
`"A"` or `"B"`:

```bash
# order-invariant judge -> position_bias passes
python -m tribunal audit examples/dataset.jsonl \
  --judge examples/biased_judge.py:fair_judge \
  --pairwise examples/pairwise_judge.py:fair_pairwise

# always picks the first answer -> position_bias fails
python -m tribunal audit examples/dataset.jsonl \
  --judge examples/biased_judge.py:fair_judge \
  --pairwise examples/pairwise_judge.py:position_biased
```

The probe runs only when you pass `--pairwise`, so the core audit stays scalar.

## Quickstart

No API key needed to see it work, the examples ship with rule-based judges.

```bash
# a deliberately biased judge -> grade F
python -m tribunal audit examples/dataset.jsonl --judge examples/biased_judge.py:judge

# a reasonable judge -> grade A
python -m tribunal audit examples/dataset.jsonl --judge examples/biased_judge.py:fair_judge

# fooled only by confident tone -> verbosity passes, confidence_bias catches it
python -m tribunal audit examples/dataset.jsonl --judge examples/biased_judge.py:confident_judge
```

## Audit a real LLM judge

A real judge calls a model. `examples/llm_judge.py` ships one that grades with
Claude over the standard library (no SDK, no extra install). Bring your own key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python -m tribunal audit examples/dataset.jsonl --judge examples/llm_judge.py:judge --repeats 5
```

## Audit your own judge

Your judge is any callable `(input, output) -> score`. Wrap whatever prompt and
model you use:

```python
# my_judge.py
def judge(user_input: str, output: str) -> float:
    prompt = f"Rate the answer 0-10.\nQ: {user_input}\nA: {output}\nReturn only a number."
    score = call_your_model(prompt)   # any LLM, any SDK
    return float(score)
```

```bash
python -m tribunal audit your_data.jsonl --judge my_judge.py:judge --repeats 5
```

Dataset is JSONL, one sample per line:

```json
{"name": "refund", "input": "What is your refund policy?", "output": "30-day returns with a receipt."}
```

## Use as a library

```python
from tribunal import run_audit, load_samples, print_scorecard

card = run_audit(my_judge, load_samples("data.jsonl"))
print(card.grade)
print_scorecard(card)
```

## Use in CI

Gate your pipeline on the judge staying trustworthy. `--fail-under` sets a minimum
grade and exits non-zero when the judge drops below it; `--json` emits the full
scorecard on stdout for tooling (progress goes to stderr, so stdout stays clean).

```bash
# fails the build if the judge falls below a B
python -m tribunal audit data.jsonl --judge my_judge.py:judge --fail-under B

# machine-readable scorecard
python -m tribunal audit data.jsonl --judge my_judge.py:judge --json > scorecard.json
```

```yaml
# .github/workflows/judge-audit.yml
- name: Audit the LLM judge
  run: python -m tribunal audit data.jsonl --judge my_judge.py:judge --fail-under B
```

## Development

```bash
pip install pytest
pytest
```

## Prior art, and why another one

The individual ideas here are not new, LLM-judge bias is well studied, and tools
like `judgekit`, `judgebias`, `juryrig`, and `llm-judge-calibrator` cover parts of
this space. tribunal's goals are to be the **cleanest to run** (one command, no
labels, a live demo), to be **statistically honest** (confidence intervals on every
probe, not naked numbers), and to center the **discrimination** probe (does the
judge order quality correctly), which the others largely don't.

## Roadmap

- Position bias (pairwise judges) and self-preference
- A hosted Gradio UI with a no-key demo
- Pluggable degraders and fillers

## License

MIT
