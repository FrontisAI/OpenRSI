# Third-party notices

## Optimizer speedrun baseline

The baseline is obtained separately from Prime Intellect’s Frontier Automated Speedrun, revision `38e258afefb1ce206dd7595aa71d7740da405742`. It adapts Keller Jordan’s Modded-NanoGPT Optimization Benchmark trainer. The MIT license applies to Keller Jordan’s upstream material, copyright (c) 2024 Keller Jordan. [Prime Intellect baseline](https://github.com/PrimeIntellect-ai/frontier-automated-speedrun/blob/38e258afefb1ce206dd7595aa71d7740da405742/train_gpt_simple.py) · [Track 3 trainer](https://github.com/KellerJordan/modded-nanogpt/blob/5abb30686e5195c3266e25569f754b9c0e71437e/records/track_3_optimization/train_gpt_simple.py) · [MIT license](third_party/modded-nanogpt/LICENSE)

## Agentic-Brain OEC planner

Agentic-Brain contributors, revision `f4ad1ccea4ca187c33f541fa47d74893413909f4`. The planning instructions in `nanorsi/oec_prompts.py` adapt `portfolio_search_brain_v11.yaml` to select experiments by training steps and validation loss and schedule evaluations on fixed seeds. The upstream material is licensed for noncommercial use under CC BY-NC 4.0. [License text](third_party/oec/LICENSE) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## FineWeb shards

The data preparation script retrieves GPT-2-tokenized shards from `kjj0/fineweb10B-gpt2`, revision `889765ea1f903759787add96995d81171b632d0c`. The package includes the file manifest and checksums. The data is obtained separately under the dataset's terms. [Tokenized shard repository](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c) · [FineWeb dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
