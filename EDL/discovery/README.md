# MLE-Lite discovery loop

This directory contains the search controller used for the MLE-Lite experiments in *Evidence-Driven Discovery Loops for AI-Train-AI*. The outer loop records each trial, groups related programs into directions and updates their histories. OEC reads direction cards and can request histories and source code before committing its next Improve, Crossover or new-direction experiments.

| Paper concept | Implementation |
| --- | --- |
| Candidate graph and trial journal | [Journal and Node](third_party/aira-evo/src/dojo/core/solvers/utils/journal.py) |
| Direction registry and decision-linked histories | [Direction registry](third_party/aira-evo/src/dojo/solvers/evo/direction_registry.py) · [History](third_party/aira-evo/src/dojo/solvers/evo/search_brain_history.py) |
| Inspection, portfolio checks and reservation | [Tools](third_party/aira-evo/src/dojo/solvers/evo/search_brain_tools.py) · [Portfolio planner](third_party/aira-evo/src/dojo/core/solvers/operators/portfolio_search_brain.py) |
| Execution, repair and feedback | [Evolutionary solver](third_party/aira-evo/src/dojo/solvers/evo/evo.py) · [Evaluator adapter](third_party/aira-evo/examples/mle_bench/base_task.py) |
| Search limits and model settings | [EDL configuration](tts_search/configs/search/edl.yaml) · [Kimi](tts_search/configs/litellm/kimi.yaml) · [GLM](tts_search/configs/litellm/glm.yaml) |
| Numerical source selection | [Numerical reference](tts_search/configs/search/numerical.yaml) · [Fixed-operation presets](docs/fixed-operations.md) |

## Offline checks

From the OpenRSI repository root, start in `EDL/discovery/`. The pinned environment supports the controller, the HTTP client and its regression tests. Model training takes place on the evaluator.

```sh
cd EDL/discovery
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-verification.txt
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/third_party/aira-evo/src${PYTHONPATH:+:$PYTHONPATH}"
LOGGING_DIR="$PWD/.test-logs" WANDB_MODE=disabled LITELLM_LOCAL_MODEL_COST_MAP=True \
  python -m pytest -q tests third_party/aira-evo/tests

python scripts/evaluate_airaevo.py --config-name edl_kimi --cfg job
python scripts/evaluate_airaevo.py --config-name edl_glm --cfg job
```

The last two commands print the experiment configurations with environment references intact. Neither command starts a job.

## Prepare the benchmark input

The released recipes use the supplement's validation-search/final-submit protocol (`legacy` in the source). Each task has two prepared views. Search scores programs on the validation view. The runner selects using validation results and re-executes the selected program on the final-test view. Acquire each competition's data and leaderboard under the upstream terms and prepare these two views for your evaluator. [MLE-bench](https://github.com/openai/mle-bench)

The input builder combines your local task descriptions and dataset previews with the shared prompt and the 22-task scoring manifest. For every selected task, supply the following UTF-8 files. Preview files describe the visible datasets and submission schemas and should match the actual evaluator mounts.

```text
<validation-root>/<task>/data/public/description.txt
<validation-root>/<task>/info/data_description.txt
<test-root>/<task>/info/data_description.txt
<leaderboard-root>/<task>/info/public_leaderboard.csv
```

```sh
python scripts/prepare_mle.py \
  --validation-root /path/to/local/validation \
  --test-root /path/to/local/test \
  --sandbox-validation-root /path/on/evaluator/validation
```

The default output is `data/eval.parquet`. Add `--task leaf-classification` to prepare one task. An existing compatible Parquet with `prompt` and `metadata` columns can be selected with the Hydra override `data.eval_data=/absolute/path/to/eval.parquet`. Competition text and example records are read from the local views. With the original descriptions, previews and mount prefix, the builder reproduced all 22 archived rows field for field. [Task manifest](data/tasks.json) · [Shared prompt](data/prompt.json)

## Run an experiment

Provide an OpenAI-compatible model endpoint, a compatible asynchronous evaluator service and local leaderboard files. The client submits programs with `POST /api/v1/jobs` and polls `GET /api/v1/jobs/{job_id}` using the resource's `X-API-Key`. The evaluator runs each program in an isolated worker with the selected task's public files exposed through `DATA_DIR`. It returns the run log, execution status, runtime and numeric score. The exact request and response fields are in the client and task adapter. [Job client](tts_search/reward_func_utils.py) · [Task adapter](third_party/aira-evo/examples/mle_bench/base_task.py)

Copy `.env.example` to `.env` and set the variables there. `MLEBENCH_TEST_ROOT` uses the evaluator's path namespace. `MLEBENCH_LEADERBOARD_DIR` uses the controller's local filesystem. Export the variables in your shell, then prepare task configurations and inspect them before launching.

```sh
set -a
. ./.env
set +a

python scripts/evaluate_airaevo.py --config-name edl_kimi prepare_only=true
python scripts/evaluate_airaevo.py --config-name edl_kimi \
  'search.runner.task_list=[leaf-classification]' n_samples_per_task=1
```

For the full configuration, supply the full input table and run the Kimi or GLM command without task/repeat overrides. Each of 22 tasks uses three independent search runs, a 12-hour sandbox budget and an 18-hour combined model/sandbox budget. The original concurrency ceilings are 66 for the model and evaluator. To fit your infrastructure, set `llm_concurrency`, `sandbox.concurrency` and `search.runner.task_concurrency`. Each output directory contains per-step evidence, task statistics, a `summary.csv` and a `runner_failures.json`. The paper's reported scores require full benchmark runs. Release checks covered the controller tests, configuration preparation for all 22 tasks and a one-task validation-to-final-submit run with local model and evaluator stubs.

The supplement supplies the Kimi K2.6 and GLM 5.2 gateway recipes. NatureBench Lite uses a separate benchmark adapter, and the manuscript's additional backbones and newer OEC ablations require their own run configurations. [Attribution and license scope](THIRD_PARTY_NOTICES.md)
