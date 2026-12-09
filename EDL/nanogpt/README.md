# EDL on the nanoGPT optimizer speedrun

EDL uses OEC as its search policy. OEC plans experiments against a fixed nanoGPT training program. A code worker implements each optimizer change, and the evaluator trains it under the same data and evaluation protocol. The objective is to reduce the training steps needed to reach a mean validation loss below 3.27859 across eight seeds.

The paper compares the best certified step count over 24 hours of search on eight L20X GPUs (140 GB each). The controller starts from the published 3,290-step baseline. The repository contains the search and evaluation implementation. The paper's run directories and trained checkpoints are outside this release.

## Check the controller on a CPU

From the OpenRSI repository root, enter the nanoGPT directory and use Python 3.11 or newer. The trainer download is pinned by revision and SHA-256. Once the trainer and Python dependencies are installed, the controller tests run offline with synthetic model responses and evaluation records.

```sh
cd EDL/nanogpt
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/prepare_baseline.py
NANOGPT_OFFLINE_VALIDATION=1 python -m pytest -q
```

## Prepare a training host

Use a Linux host with eight idle CUDA GPUs, CUDA-enabled PyTorch, Git, bubblewrap, and util-linux. The launcher uses `setpriv` to switch to dedicated UID/GID `620081`. The controller needs permission to assign files to that UID, create user and network namespaces, and expose the devices to the training processes. Make `torchrun` available inside the sandbox under `/usr` or `/usr/local`.

In `nanogpt/`, download 40 training shards (4 billion GPT-2 tokens) and one validation shard. The materializer checks the pinned SHA-256 of every shard. Allow about 8.2 GB of disk space for the data.

```sh
python scripts/materialize_data.py --root assets/fineweb10B
cp .env.example .env
```

Edit `.env` to specify your model, HTTPS Anthropic Messages endpoint and API key. The endpoint must support native tool calls and reasoning. `ANTHROPIC_REASONING_EFFORT` is optional.

## Start a search

Run the live model check, training check, and process-stop check before launching the controller. Give each check its own output directory.

```sh
python scripts/lite_native_smoke.py --env .env --output preflight/model-check
python scripts/gpu_smoke.py --root preflight/training-check
python scripts/gpu_stop_smoke.py --root preflight/stop-check
python scripts/launch.py --env .env --run runs/optimizer-search
```

The launcher detaches the controller and reports its PID and run path. It runs until stopped. To compare a 24-hour window like the paper’s, issue the stop command at the end of that window. Use the following commands as needed.

```sh
python scripts/run_search.py status --run runs/optimizer-search
python scripts/run_search.py stop --run runs/optimizer-search
python scripts/resume.py --env .env --run runs/optimizer-search
```

## Search and evaluation

A portfolio has up to five execution slots. The planner reads direction summaries and candidate source, then commits experiments for implementation or requests another evaluation of existing code. New code starts with one canonical seed. For a new evaluation request, the controller trains the requested number of seeds afresh at the chosen step count. A one-seed run followed by an eight-seed run costs nine trials. Certification requires all eight canonical seeds, a mean validation loss strictly below 3.27859, and fewer steps than the incumbent.

The planning instruction includes the frozen baseline source. The initial message supplies the task contract, current directions, evaluation results and pending decisions. The model can request further evidence during the round.

## Repository guide

| Path | Role |
| --- | --- |
| `assets/`, `scripts/materialize_data.py` | The manifest pins the FineWeb shards. The materializer downloads and verifies them. |
| `scripts/prepare_baseline.py` | Installs the pinned upstream trainer in `baseline/`. This source is the starting point for optimizer experiments. |
| `scripts/launch.py`, `scripts/resume.py`, `scripts/run_search.py` | Start or resume the controller in the background. The underlying CLI also reports status and handles stop requests. |
| `nanorsi/` | `search.py` coordinates experiments. `oec_loop.py` provides the planner's evidence and tools, `executor.py` applies the worker's edits, and `runner.py` schedules evaluations. |
| `nanorsi/research_index.py`, `nanorsi/search_materials.py`, `nanorsi/direction_cards.py` | Turn evaluation records into comparisons, node reports and method-family summaries for subsequent planning. |
| `runtime/inner.py` | Executes the training command inside the sandbox prepared by `nanorsi/sandbox.py`. |
| `scripts/lite_native_smoke.py`, `scripts/gpu_smoke.py`, `scripts/gpu_stop_smoke.py` | Exercise model tool calls and code delivery, eight-GPU training, and stopping the training process tree. |
| `scripts/render_paper_prompts.py` | Renders the planner messages for inspection. |
| `tests/`, `third_party/` | Controller and evaluation tests with synthetic fixtures, and upstream license texts. |

The adapted OEC planner prompt in `nanorsi/oec_prompts.py` carries the upstream CC BY-NC 4.0 terms. Source credits, third-party license texts and data provenance appear in [NOTICES.md](NOTICES.md).
