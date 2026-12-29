# PAST: Policy-Archive Search at Test Time

**Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery** · ICLR 2027

Haijian Lu · Yuanhao Zeng · Kai Wu · Wei Wang (corresponding author) · Jing Liu

[Project page](https://cnfjlhj.github.io/PAST/) · [Two-minute overview](https://cnfjlhj.github.io/PAST/#video-overview) · [Results](https://cnfjlhj.github.io/PAST/#results) · [CPU example](#try-the-selector-on-cpu) · [Quick start](#quick-start) · [Citation](#citation)

**What if we could show an earlier policy the solutions we found after we stopped training it?**

Suppose a search has just found a better way to pack 26 circles into a square. We want to keep that arrangement. We might also want to try an earlier policy that was exploring a different part of the problem.

PAST keeps the two choices separate. The **Solution Archive** holds the solutions available now. The **Policy Archive** lets us restore an earlier LoRA adapter and its optimizer state. The restored policy sees the updated solution context, generates fresh attempts, and learns from those attempts.

- **To see the choice in code**, run the [CPU example](#try-the-selector-on-cpu). The higher-scoring child and the policy chosen for training are different.
- **To compare runs**, open the [interactive results](https://cnfjlhj.github.io/PAST/#results). A historical revisit costs another batch, so matching the number of updates and matching the number of rollouts answer different questions.
- **To run training**, follow the [CUDA setup](#cuda-runtime) or the [Ascend guide](NPU_SETUP.md), then check the task's sampling budget.

## Method

1. Evaluate the candidates and merge useful ones into the Solution Archive.
2. Choose a training parent from the Policy Archive. ProgressEMA uses both the rewards a policy achieved and the progress observed when its children were evaluated.
3. When revisiting an older parent, restore its adapter and optimizer and collect a fresh on-policy batch against the current solutions.
4. Train the selected parent and save the result as a new child. The parent remains available for later rounds.

Selecting the latest state every time recovers Current-only continuation.

Choose one method per run. The first line below selects PAST.

```bash
export NANODISCOVER_METHOD=past          # PAST
# export NANODISCOVER_METHOD=current_only  # latest-state continuation
# export NANODISCOVER_METHOD=ug_ttt        # ensemble comparison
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

## Try the selector on CPU

Run this example from the repository root with Python 3.12. It uses only the standard library, two illustrative rewards, and a temporary file in place of a trained adapter.

The child scores higher, yet the next training parent is the root. Why? For this example we set `exploit_probability=0.0` to show the historical branch. The root gets credit for the child's improvement of 0.25. The child has no evaluated descendants yet. The paper uses 0.7, as shown above.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from core.policy_archive import PolicyArchive

with TemporaryDirectory() as tmp:
    work = Path(tmp)
    archive = PolicyArchive(
        work / "archive.json", expected_rollouts=1,
        selector="exact_max_ema_progress_v1", exploit_probability=0.0,
    )
    root = archive.select(epoch=0)
    archive.record_direct_batch(root.policy_id, epoch=0, rewards=[0.50])
    parent = archive.select_training_parent(epoch=0)

    # The selector only needs a distinct checkpoint path and contents here.
    stub = work / "demo.bin"
    stub.write_bytes(b"illustrative checkpoint")
    child = archive.append_child(
        parent_policy_id=parent.policy_id, adapter_path=str(stub), optimizer_state_dir=None,
    )
    archive.record_direct_batch(child.policy_id, epoch=1, rewards=[0.75])
    print(archive.ema_progress_scores())                      # {'policy-root': 0.25}
    print(archive.select_training_parent(epoch=1).policy_id)  # policy-root
```

See the [selector implementation](core/policy_archive.py) and [regression tests](tests/test_policy_archive_ema_selector.py) for the full selection rule.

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
| Circle packing with 26 circles | `circle_packing` | maximize the sum of the 26 radii |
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

The next command replaces a file in the active Ray installation. Apply the [bundled patch](patches/README.md) only inside the dedicated environment above.

```bash
cp patches/vllm_engine_stage.py \
  "$(python -c 'import os, ray; print(os.path.dirname(ray.__file__))')/llm/_internal/batch/stages/vllm_engine_stage.py"
```

Candidate evaluation runs model-generated Python. Use isolated, disposable workers without credentials or private data. The separate evaluator environments below manage dependencies only. For CP26, run the following commands.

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

After installation, run the CP26 smoke test on a compatible CUDA node. It requests one epoch with one seed and two rollouts to check the training path.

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

For a full run, inspect the preset before switching to `run_all.sh`. The [four-H100 CP26 preset](tasks/circle_packing/launchers/configs/qwen3_8b_4xH100.sh) sets 8 seeds × 64 rollouts each, or **512 rollouts per direct batch**. The paper uses 8 × 8, or **64**. A historical revisit adds a fresh batch. Check the effective settings after the launcher loads its preset.

Launcher guides are available for [CP26](tasks/circle_packing/launchers/README.md), [AC1](tasks/ac1/launchers/README.md), and [Erdős](tasks/erdos/launchers/README.md).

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

[View the live page](https://cnfjlhj.github.io/PAST/) or serve the same files locally at <http://localhost:8000/>:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

To create a single offline HTML file, run these commands from the repository root with the standard library:

```bash
python3 scripts/build_standalone.py
python3 -m unittest discover -s tests -p 'test_site.py'
```

Open `outputs/past-project-page.html` in a browser with JavaScript enabled. The export embeds the interactive figures, results, video, poster, and English captions. Use `--output PATH` to choose a different destination. The small [redirect in docs/](docs/past-project-page.html) keeps old web links working.

## Citation

```bibtex
@inproceedings{lu2027past,
  title     = {Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery},
  author    = {Lu, Haijian and Zeng, Yuanhao and Wu, Kai and Wang, Wei and Liu, Jing},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://cnfjlhj.github.io/PAST/}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## License and acknowledgements

Original PAST contributions are released under the [MIT License](LICENSE). Third-party components retain their respective terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and `licenses/`.

PAST builds on the public `nanodiscover` implementation and the TTT-Discover and UG-TTT research codebases. Ray Data LLM and Lucide components are acknowledged in the third-party notices.
