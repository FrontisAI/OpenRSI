# Improve-only source selection on MLE-Lite

The paper’s fixed-operation study asks which past experiment to refine when the next operation is already set to Improve. The eight presets below give a single parent-selection signal weight 1 and all others weight 0. They retain initial Draft trials and failure-triggered Debug, disable the operation router, and set the probability of Crossover to zero. [Archived Hydra presets](../tts_search/configs/ablation/)

| Paper signal | Hydra preset |
| --- | --- |
| Quality | `improve_current_quality` |
| Best-hit | `improve_best_hit` |
| Validity | `improve_validity` |
| Lineage trend | `improve_lineage_trend` |
| Required gain | `improve_required_gain` |
| Expected cost | `improve_expected_cost` |
| Saturation | `improve_attempt_saturation` |
| Failure streak | `improve_failure_streak` |

With the dependencies from the [MLE-Lite guide](../README.md) installed, run this from `discovery/` to inspect the resolved choice of solver and weights without launching any trials.

```sh
python scripts/evaluate_airaevo.py --config-name edl_kimi \
  search=numerical +ablation=improve_validity seed=44 \
  experiment_name=improve_validity_kimi --cfg job
```

Replace `improve_validity` with another preset to change the signal. Keep `search=numerical` to select the weighted parent sampler. The example uses the supplied Kimi model configuration. To launch a search with that model, prepare the MLE data, sandbox and model endpoint as described in the guide, then omit `--cfg job`.

The reported study used Frontis-MA1-35B, three runs of the 22 tasks, seed 44, a 12-hour sandbox budget and an 18-hour combined model and sandbox budget per run. The numerical sampler keeps its temperature at 1. The paper also reports five Crossover conditions. The supplied experiment presets cover the eight Improve conditions. Reproducing the paper’s model calls requires configuring a Frontis-MA1-35B endpoint.
