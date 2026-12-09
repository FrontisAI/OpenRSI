# AI4AI-Bench integration

From the `ai4ai-bench/` controller directory, prepare the benchmark and the assets for the task you want to run. The controller uses the benchmark checkout on the host for task declarations, solution seeds, evaluators and orchestration. The published task images supply the training frameworks and frozen scoring environments. Each task also needs its own host-side asset directory.

## Install the pinned checkout

Use Git, Bash and Python 3.11 or later. Run these commands in the same shell, choosing a new destination for the benchmark. The detached checkout must be at commit `5ced1e2eb1882baf52e6d928f9257006aa71968c`. [Upstream source at this revision](https://github.com/Einsia/AI4AI-Bench/tree/5ced1e2eb1882baf52e6d928f9257006aa71968c)

```sh
export AABENCH_ROOT="$(pwd -P)"
mkdir -p "$AABENCH_ROOT/.local"
export AI4AI_ROOT="$AABENCH_ROOT/.local/AI4AI-Bench"
git clone --no-checkout https://github.com/Einsia/AI4AI-Bench.git "$AI4AI_ROOT"
git -C "$AI4AI_ROOT" checkout --detach 5ced1e2eb1882baf52e6d928f9257006aa71968c
patch="$AABENCH_ROOT/integrations/ai4ai-bench.patch"
git -C "$AI4AI_ROOT" apply --check --index "$patch" && git -C "$AI4AI_ROOT" apply "$patch"

python3 -m venv "$AABENCH_ROOT/.venv"
. "$AABENCH_ROOT/.venv/bin/activate"
python -m pip install "${AI4AI_ROOT}[assets]"
python -B "$AABENCH_ROOT/integrations/verify.py" "$AI4AI_ROOT"
```

The verifier checks the revision, integration lock, strict host contract and task source hash. It generates all eight controller overlays and checks each patch against a fresh copy of its solution seed. It runs TOFU in mock mode and builds the real OPD score configuration in a temporary directory. These checks run on CPU without Docker, assets or API credentials.

## Prepare one task on the execution host

Use Linux amd64 with disk space for the selected image, assets, intermediate downloads and runs. Install an NVIDIA driver, NVIDIA Container Toolkit, Docker with GPU access, and the native Claude Code executable on `PATH` (or set `CLAUDE_BINARY`). The upstream reference hardware is one B300. Set `MODEL` to the model ID served by your endpoint. Supply `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in the launch environment, and `ANTHROPIC_BASE_URL` for a custom HTTPS endpoint. Gated assets require provider access and may require `HF_TOKEN`.

```sh
export TASK=ddpo_sd15_aesthetic
export AI4AI_ASSETS="$AABENCH_ROOT/.local/assets"
image="$(python -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["environment"]["image"])' \
    "$AI4AI_ROOT/tasks/$TASK/task.toml")"
docker pull "$image"

python "$AI4AI_ROOT/tools/prepare_assets.py" --task "$TASK" --assets "$AI4AI_ASSETS/$TASK"
python "$AI4AI_ROOT/tools/prepare_assets.py" --task "$TASK" --assets "$AI4AI_ASSETS/$TASK" --execute
python "$AI4AI_ROOT/tools/verify_assets.py" --task "$TASK" --assets "$AI4AI_ASSETS/$TASK" --hash
bash "$AABENCH_ROOT/start_task.sh" "${MODEL:?set MODEL to your model ID}" "$TASK" --check
```

The first asset command prints the acquisition plan. The second materializes the aliases, including derived data for tasks that require it. Put asset staging and the final asset directory on the same filesystem. The task declaration supplies the public immutable image reference. Published images can run with an uninitialized OPD `verl` submodule. Its gitlink (`7aed6b230776f963fa09509c10d9c3a767d1102c`) is a source-build input. [Upstream asset preparation](https://github.com/Einsia/AI4AI-Bench/blob/5ced1e2eb1882baf52e6d928f9257006aa71968c/tools/docs/assets.md) · [Published image digests](https://github.com/Einsia/AI4AI-Bench/blob/5ced1e2eb1882baf52e6d928f9257006aa71968c/tools/docs/published-images.md)

## Task adapters

The DDPO solution launcher calls `scripts/train.py` from the pinned ddpo-pytorch image. OPD passes its score process three environment settings for local shared-memory IPC. The integration includes a host contract covering the patched orchestration files. The verify command checks the installed files and all eight task overlays.

For DPO, the controller accepts the benchmark’s locked starting policy or one specific alternate model-tree digest used in the experiments. The alternate requires an exact training-data match. Formal records which model digest was used.

See [third-party notices](../NOTICES.md) for source revisions and licenses.
