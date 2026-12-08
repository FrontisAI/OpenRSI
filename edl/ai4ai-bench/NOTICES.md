# Third-party notices

## DDPO and DiGress

- `rsi/task_templates/ddpo_algorithm.py` adapts Kevin Black’s DDPO trainer with the AI4AI-Bench change to save a checkpoint at epoch zero. Copyright (c) 2023 Kevin Black. [Upstream trainer](https://github.com/kvablack/ddpo-pytorch/blob/1958463f020112c9a7bc85768d296daacc2e1b4b/scripts/train.py) · [Benchmark patch](https://github.com/Einsia/AI4AI-Bench/blob/5ced1e2eb1882baf52e6d928f9257006aa71968c/tasks/ddpo_sd15_aesthetic/environment/offline_assets_and_epoch_zero_save.patch) · [MIT license](integrations/notices/ddpo-pytorch-LICENSE)
- `rsi/task_templates/digress_algorithm.py` reproduces the DiGress discrete diffusion model. Copyright (c) 2012-2022 Clement Vignac, Igor Krawczuk, Antoine Siraudin. [Upstream model](https://github.com/cvignac/DiGress/blob/780242b8d3e7d78316bb5cf90c639fb0cd4c6079/src/diffusion_model_discrete.py) · [MIT license](integrations/notices/DiGress-LICENSE)

## AI4AI-Bench integration

`integrations/ai4ai-bench.patch` modifies code from AI4AI-Bench, distributed under Apache License 2.0. [Integration changes](integrations/README.md) · [Apache license](integrations/notices/AI4AI-Bench-LICENSE) · [Upstream notices](integrations/notices/AI4AI-Bench-THIRD_PARTY_NOTICES.md)

## Agentic-Brain OEC planner

Agentic-Brain contributors, revision `f4ad1ccea4ca187c33f541fa47d74893413909f4`. The session, history and prompt modules adapt `portfolio_search_brain.py`, `search_brain_history.py` and `portfolio_search_brain_v11.yaml` for single-experiment planning and outcome tracking. The upstream material is licensed for noncommercial use under CC BY-NC 4.0. [License text](third_party/oec/LICENSE) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
