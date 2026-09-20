# PAST: Policy-Archive Search at Test Time

PAST extends test-time training with a **Policy Archive**. Instead of always updating the latest trainable state, it can restore an earlier LoRA adapter together with its optimizer state, pair it with the current **Solution Archive**, collect fresh on-policy rollouts, and append the resulting child policy to the archive.

The repository contains the PAST runtime, Current-only and UG-TTT comparison paths, mathematical discovery tasks, CUDA and Ascend launchers, tests, and the interactive project page.

## Method

A PAST round follows four steps:

1. **Evaluate:** verify generated candidates and merge useful solutions into the current Solution Archive.
2. **Select:** choose an eligible policy state from the Policy Archive.
3. **Continue:** restore the selected adapter and optimizer state, then collect fresh rollouts under the current solution context.
4. **Append:** train the selected state and store the resulting child policy.

The latest state remains eligible, so selecting it at every round recovers Current-only continuation.

Set the method with:

```bash
export NANODISCOVER_METHOD=past          # PAST
export NANODISCOVER_METHOD=current_only  # latest-state continuation
export NANODISCOVER_METHOD=ug_ttt        # ensemble comparison
```

The paper configuration uses ProgressEMA:

```bash
export NANODISCOVER_METHOD=past
export NANODISCOVER_PAST_POLICY_SELECTOR=exact_max_ema_progress_v1
export NANODISCOVER_PAST_EXPLOIT_PROBABILITY=0.7
export NANODISCOVER_PAST_EMA_ETA=0.95
export NANODISCOVER_PAST_HISTORICAL_RULE=ema_argmax
export NANODISCOVER_PAST_SELECTOR_SEED=0
```

## Repository layout

```text
.
├── config.py, main.py, utils.py   # runtime entrypoints
├── core/                          # generation, training, archives, selectors
├── tasks/                         # task definitions and launchers
├── tests/                         # unit and runtime tests
├── patches/                       # Ray Data LLM LoRA dispatch patch
├── docs/                          # interactive project page
├── scripts/                       # project-page build utility
└── licenses/                      # third-party license texts
```

The paper evaluates three Qwen3-8B discovery tasks:

| Task | Runtime key | Objective |
|---|---|---|
| Circle packing with 26 circles | `circle_packing` | maximize packing radius |
| First autocorrelation inequality | `ac1` | minimize the verified upper bound |
| Erdős minimum-overlap problem | `erdos` | minimize overlap |

## Installation

### CUDA runtime

The reference CUDA environment uses Python 3.12 and the pinned dependencies in `requirements.txt`:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Install the bundled Ray Data LLM patch:

```bash
cp patches/vllm_engine_stage.py \
  "$(python -c 'import os, ray; print(os.path.dirname(ray.__file__))')/llm/_internal/batch/stages/vllm_engine_stage.py"
```

Each task uses a separate evaluator environment. For CP26:

```bash
uv venv --python 3.12 .venv-eval-cp26
uv pip install --python .venv-eval-cp26/bin/python \
  -r tasks/circle_packing/requirements.txt
export NANODISCOVER_EVAL_PYTHON="$PWD/.venv-eval-cp26/bin/python"
```

Use the corresponding task requirements for AC1 or Erdős.

### Ascend runtime

Ascend requires a vendor-compatible CANN, PyTorch, `torch_npu`, Ray, DeepSpeed, PEFT, and `vllm-ascend` environment. Follow [`NPU_SETUP.md`](NPU_SETUP.md) for the CP26 launcher.

## Quick start

A minimal CUDA CP26 run uses the single-node smoke launcher:

```bash
source .venv/bin/activate

export NANODISCOVER_CIRCLE_PACKING_CONFIG=qwen3_8b_4xH100
export NANODISCOVER_CIRCLE_PACKING_N=26
export NANODISCOVER_EVAL_PYTHON="$PWD/.venv-eval-cp26/bin/python"
export NANODISCOVER_LOG_ROOT="$PWD/logs/cp26-smoke"

export NANODISCOVER_METHOD=past
export NANODISCOVER_PAST_POLICY_SELECTOR=exact_max_ema_progress_v1
export NANODISCOVER_PAST_EXPLOIT_PROBABILITY=0.7
export NANODISCOVER_PAST_EMA_ETA=0.95

bash tasks/circle_packing/launchers/single_node/run_smoke.sh
```

For a full configured run, replace `run_smoke.sh` with `run_all.sh`. AC1 and Erdős provide the same launcher structure under their task directories. Hardware presets live in each task's `launchers/configs/` directory.

Run artifacts are written below `NANODISCOVER_LOG_ROOT`. Set `NANODISCOVER_RESUME_DIR` to continue an existing run.

## Tests

Install the lightweight test dependencies and run the CPU test suite:

```bash
uv run --with-requirements requirements-test.txt \
  python -m pytest -q -m "not runtime" tests/
```

With PyTorch and the training dependencies installed, run the runtime-dependent tests with:

```bash
python -m pytest -q -m runtime tests/
```

The test suite covers archive updates, policy selection, optimizer-state persistence, seed control, task evaluators, project-page data, and launcher contracts.

## Project page

Serve the interactive page locally:

```bash
python3 -m http.server --directory docs 8000
```

A self-contained build is included at [`docs/past-project-page.html`](docs/past-project-page.html). Regenerate it with:

```bash
python3 scripts/build_standalone.py
```

Repository HTML viewers may require scripts to be enabled for the interactive controls.

The page includes method diagrams, task-level trajectories, aligned three-seed comparisons, matched-rollout summaries, and recorded case studies.

## License and acknowledgements

Original PAST contributions are released under the [MIT License](LICENSE). Third-party components retain their respective terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and `licenses/`.

PAST builds on the public `nanodiscover` implementation and the TTT-Discover and UG-TTT research codebases. Ray Data LLM and Lucide components are acknowledged in the third-party notices.
