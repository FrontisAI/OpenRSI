# EDL on AI4AI-Bench

This framework uses Claude Code to run evidence-guided searches in AI4AI-Bench research workspaces. The OEC planner chooses an experiment and its sources. A coding agent implements the method, and a controller runs training and evaluation in the task image. Each completed experiment contributes a report and its source to the next planning round.

## Paper protocol and results

The paper compares EDL and a single Claude Code session on eight tasks, using DeepSeek-V4.1-Flash and one L20X GPU (140 GB) per task. Each method had four hours of exploration. The selected method then entered a fresh Formal run with up to twelve hours of execution. OpenR1 code SFT and RAGEN Sokoban GRPO exceeded the GPU memory available for these experiments.

The table gives local Formal scores reported in the paper. The arrow indicates the preferred direction. During Explore, the agent receives a separate, faster proxy metric.

| Task identifier | Formal metric | Single CC | EDL |
| --- | --- | ---: | ---: |
| `ddpo_sd15_aesthetic` | Aesthetic score ↑ | 9.33 | **18.71** |
| `digress_qm9_graph_diffusion` | NLL ↓ | 65.02 | **42.26** |
| `dpo_preference_alignment` | IFEval accuracy ↑ | 0.4818 | **0.5133** |
| `model_soup_clip_imagenetv2` | Top-1 accuracy ↑ | 0.6970 | **0.6986** |
| `openunlearning_tofu_npo_llama3p2_1b` | Unlearning score ↑ | 0.9491 | **0.9994** |
| `owl_wanda_opt6p7b_70pct` | Perplexity ↓ | 18.52 | **17.67** |
| `ultrafeedback_bt_rm_rewardbench` | RewardBench score ↑ | 64.66 | **72.39** |
| `opd_math_1p5b` | Math accuracy ↑ | **0.4260** | 0.4182 |

## Try the controller locally

Run these commands from the OpenRSI repository root with Python 3.11 or later. The catalog check prints the number and digest of the capabilities defined for each task. The test suite runs on CPU. PyTorch is optional for one DDPO test.

```sh
cd EDL/ai4ai-bench
python3 -m venv .venv
. .venv/bin/activate
python scripts/validate_capabilities.py
python -m pip install pytest
python -m pytest -q tests/
```

## Run an experiment

Use a Linux host with Docker, NVIDIA GPU support, the native Claude Code executable, and access to a compatible model endpoint. Follow the setup guide to prepare the pinned AI4AI-Bench checkout, task image and model/data assets. Set `MODEL` to your endpoint’s model identifier. The launcher accepts environment variables or a local `.env` file. [Benchmark and asset setup](integrations/README.md)

After preparing DDPO, print its schedule and check the host. The third command starts a background search with three initial drafts and the paper’s Explore and Formal time budgets.

```sh
bash start_task.sh "$MODEL" ddpo_sd15_aesthetic --dry-run
bash start_task.sh "$MODEL" ddpo_sd15_aesthetic --check
bash start_task.sh "$MODEL" ddpo_sd15_aesthetic --initial-drafts 3 \
  --reasoning-effort max --explore-seconds 14400 --auto-formal --formal-seconds 43200
```

The launcher defaults to two initial drafts and Explore only. Within the default four-hour budget, new search nodes can start during the first 3.5 hours. Admitted nodes finish their experiment. With `--auto-formal`, a final design stage uses the search results to prepare the submitted method. For the single-session CC baseline, use the pinned benchmark’s `orchestrator/trial.sh` with `--agent claude` and the same model and budgets. [Upstream baseline instructions](https://github.com/Einsia/AI4AI-Bench/blob/5ced1e2eb1882baf52e6d928f9257006aa71968c/README.md#quickstart)

Six tasks use continuous training with a task-specific time budget. Model Soup and OWL complete when they produce their constructed model. Explore uses the task’s fast evaluator. Formal evaluates the submitted artifact through the benchmark orchestrator.

## Follow a search

Use the same `RSI_RUN_ROOT` for concurrent searches so their controllers share GPU reservations. Set `RSI_BASELINE_CACHE` to reuse a matching baseline across searches. The launcher prints the controller log and search directory. Open `meta.json` for the search tree and method-family summaries, or `experience_cards.jsonl` for individual results. Each completed node links to a package containing its report, scientific source and detailed execution evidence. Its stage directories show what the agent received during planning, implementation, repair and review. Controller state lives under `.runtime/`.

## Repository guide

| Path | Role |
| --- | --- |
| `start_task.sh`, `scripts/run_search.py` | The shell launcher checks prerequisites and starts a background search. The Python CLI runs the controller and supports resuming a search. |
| `rsi/` | `tasks.py` defines task metrics and budgets. `search.py` coordinates Explore, repair, selection and Formal. `formal_design.py` prepares the final design stage. |
| `rsi/oec/`, `rsi/cc_planning.py` | Aggregate experiment history into direction summaries and operation feedback, then prepare the planner's instructions and current evidence. |
| `config/scientific_capabilities/` | One catalog per task identifies relevant scientific components and where to read their source. |
| `rsi/runtime_src/`, `rsi/task_templates/` | Execution protocol and task-specific algorithm sources that `rsi/overlay.py` assembles into the task workspace. |
| `scripts/` | `research_stage_runner.py` runs planning and review. `method_design_runner.py` and `repair_runner.py` run design and repair. Hooks report remaining time and check submissions. |
| `scripts/render_paper_prompts.py`, `scripts/validate_capabilities*.py`, `scripts/check_image_overlays.py` | Render planner messages, validate the capability catalogs and their source locations, and check overlays against task images. |
| `integrations/` | Patch and setup guide for the pinned benchmark. `verify.py` checks the host contract and task overlays. |
| `tests/`, `third_party/`, `integrations/notices/` | Framework regression tests and license texts for the planner and benchmark integrations. |

The adapted Agentic-Brain OEC planner modules carry a CC BY-NC 4.0 noncommercial license. The benchmark patch and task templates retain their upstream licenses. [Source credits and license texts](NOTICES.md)
