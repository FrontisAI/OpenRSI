<p align="center">
  <a id="openrsi" href="https://frontisai.github.io/OpenRSI/">
    <picture>
      <source media="(max-width: 620px)" srcset="assets/figures/openrsi-header-compact.svg">
      <img src="assets/figures/openrsi-header.svg" width="100%" alt="OpenRSI by Frontis AI — Training AI to improve AI. Scaling AI Research with Meta-Evolution.">
    </picture>
  </a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="assets/figures/meta-agent-compact.svg">
    <img src="assets/figures/meta-agent.svg" width="100%" alt="Meta-Agent = (Meta-Model + Agent Harness) × Discovery Harness">
  </picture>
</p>

<div align="center">

[Website](https://frontisai.github.io/OpenRSI/) &ensp; [Meta-Model](#meta-model) &ensp; [Agent&nbsp;Harness](#agent-harness) &ensp; [Discovery&nbsp;Harness](#discovery-harness) &ensp; [Getting&nbsp;Started](#getting-started) &ensp; [Contribute](#contribute)&nbsp;&ensp;&nbsp;[Citations](#citations)

</div>

**OpenRSI** is [Frontis AI](https://frontis.cn/)’s open research initiative on recursive self-improvement. Through **meta-evolution**, agents learn from past experiments to improve AI systems on new tasks.

For example, the Meta-Model proposes a lower learning rate. The Agent Harness tests it and reports accuracy. The Discovery Harness compares runs and decides whether to keep tuning or switch optimizers.

<a id="-news"></a>

## News

- **Dec 18, 2026** · [OpenMLE](https://openreview.net/forum?id=nSuEq47kb9) and [EDL](https://openreview.net/forum?id=yItsSosC14) were accepted at **ICLR 2027**.
- **Dec 14, 2026** · We released [RSI-Rewardbench](https://frontisai.github.io/RSI-Rewardbench/) with 576 experiment pairs from 31 benchmarks.
- **Dec 9, 2026** · [EDL](EDL/) joined OpenRSI with examples for MLE-Lite, AI4AI-Bench, and nanoGPT.
- **Aug 25, 2026** · [Experience-Evolving Meta Agents](https://aclanthology.org/2026.emnlp-main.873/) was accepted to the **EMNLP 2026 Main Track**.
- **Aug 9, 2026** · We open-sourced [OpenMLE Sandbox](OpenMLE-Gym/openmle-sandbox/) for distributed code execution and evaluation.

<details>
<summary>Earlier updates</summary>

- **Jul 31, 2026** · We released [Frontis-MA1](https://huggingface.co/collections/FrontisAI/frontis-ma1), the [OpenMLE stack](#openmle), and the [task and training datasets](docs/release.md).
- **Jun 25, 2026** · We published our [survey of self-improving agents](#survey).
- **Jun 23, 2026** · We released [NatureBench](https://frontisai.github.io/NatureBench/) to test whether coding agents can match published scientific results.

</details>

<a id="research"></a>
<a id="meta-model"></a>

## <img src="assets/figures/meta-model.svg" width="40" align="absmiddle" alt=""> Meta-Model

*How much does training improve the model when the search system stays the same?*

<a id="openmle"></a>
<a id="frontis-ma1"></a>

### [OpenMLE & Frontis-MA1](https://frontisai.github.io/OpenRSI/frontis-ma1.html) · ICLR 2027

OpenMLE gives agents machine learning tasks and scores their submissions. Frontis-MA1 learns from this feedback to **draft** a program, **improve** it, **debug** a failure, or combine two programs through **crossover**.

<p align="center">
  <a href="assets/figures/frontis-ma1-fig1.png"><img src="assets/figures/frontis-ma1-fig1.png" width="100%" alt="MLE-Bench Lite medal rates across model and harness combinations, with each model’s best score plotted against parameter count."></a><br>
  <sub><a href="https://arxiv.org/pdf/2607.28568#page=1">Frontis-MA1 · Figure 1</a> · MLE-Bench Lite medal rates by model and harness (left) and by model size (right).</sub>
</p>

<a id="results"></a>

On 22 MLE-Bench Lite tasks, the medal rate rose from **39.39%** for Qwen3.6-35B-A3B to **60.61%** for Frontis-MA1-35B. Both used OpenMLE-Evo with 12 hours of sandbox time per task.

[Paper](https://openreview.net/forum?id=nSuEq47kb9) · [Code](OpenMLE-ERL/) · [Weights](https://huggingface.co/collections/FrontisAI/frontis-ma1) · [Data](https://huggingface.co/datasets/FrontisAI/OpenMLE-SFT-Traces)

<details>
<summary>Training, search, and full results</summary>

OpenMLE uses [supervised fine-tuning](OpenMLE-ERL/SFT/) and [reinforcement learning](OpenMLE-ERL/RL/) to teach the same four operations that the model uses during search. [Training data and method](docs/training.md)

With the same Frontis-MA1-35B checkpoint, OpenMLE-Evo-Max reached a **71.21%** medal rate. This configuration also changes the search system, adding experience from other tasks and asynchronous multi-GPU search. [Controlled comparisons and evaluation protocol](docs/results.md)

The [technical report](https://arxiv.org/abs/2607.28568) covers both the [30B](https://huggingface.co/FrontisAI/Frontis-MA1-30B) and [35B](https://huggingface.co/FrontisAI/Frontis-MA1-35B) models. The [release guide](docs/release.md) lists BF16 and GGUF weights, training traces, and task packages.

</details>

### [NatureBench](https://frontisai.github.io/NatureBench/)

NatureBench tests whether coding agents can match or surpass published results on **90 scientific tasks** drawn from papers in Nature journals.

<p align="center">
  <a href="assets/figures/naturebench-fig1.png"><img src="assets/figures/naturebench-fig1.png" width="100%" alt="NatureBench covers cellular omics, protein biology, biomedical modeling, physical modeling, molecular design, and relational reasoning. The chart ranks 12 models by how often they surpassed published results."></a><br>
  <sub><a href="https://arxiv.org/pdf/2606.24530#page=1">NatureBench · Figure 1</a> · Examples from all six domains and the Surpass-SOTA leaderboard for the full benchmark.</sub>
</p>

In a separate [NatureBench Lite evaluation](docs/results.md#transfer-to-naturebench-lite), Frontis-MA1-35B matched or exceeded published results on **7 of 10** held-out tasks. Its base model did so on **5 of 10** with the same search adapter.

[Paper](https://arxiv.org/abs/2606.24530) · [Code](https://github.com/FrontisAI/NatureBench)

<a id="agent-harness"></a>

## <img src="assets/figures/agent-harness.svg" width="40" align="absmiddle" alt=""> Agent Harness

*Can the same model earn more medals with the right tools and skills?*

<a id="eema"></a>

### [Experience-Evolving Meta Agents (EEMA)](OpenMLE-Evo/skills/) · EMNLP 2026

EEMA turns past experiments and recurring errors into reusable skills, such as checking the required columns before writing a submission.

On MLE-Bench Lite, GPT-5.4-medium earned medals on **17 of 22 tasks** with EEMA, up from **11** with the same 12-hour budget per task. In a separate test, adding only the failure-prevention skill raised execution success from **81.4%&nbsp;to&nbsp;88.9%**.

[Paper](https://aclanthology.org/2026.emnlp-main.873/) · [Code](OpenMLE-Evo/tts_search/task_skill_guidance.py)

### [OpenMLE Sandbox](OpenMLE-Gym/openmle-sandbox/)

OpenMLE-Gym pairs each task with an evaluator. The sandbox runs the proposed code in an isolated **CPU or GPU** container, scores the submission, and returns logs the agent can use to debug the next attempt.

[Guide](OpenMLE-Gym/openmle-sandbox/README.md#cluster-deployment) · [Code](OpenMLE-Gym/) · [Data](https://huggingface.co/datasets/FrontisAI/OpenMLE-Tasks)

<a id="discovery-harness"></a>

## <img src="assets/figures/discovery-harness.svg" width="40" align="absmiddle" alt=""> Discovery Harness

*Can an agent find better solutions sooner by learning from earlier trials?*

### [Evidence-Driven Discovery Loops (EDL)](EDL/) · ICLR 2027

A change can improve its parent program and still fall short of the best score so far. EDL tracks both outcomes, along with failures and cost, to choose which programs to build on.

<p align="center">
  <a href="assets/figures/edl-fig1.png"><img src="assets/figures/edl-fig1.png" width="100%" alt="EDL uses trial history to select the next experiment. Four panels show results on nanoGPT, MLE-Lite, AI4AI-Bench, and NatureBench Lite."></a><br>
  <sub><a href="https://arxiv.org/pdf/2612.26017#page=1">EDL · Figure 1</a> · The discovery loop and its results across four benchmarks with DeepSeek V4.1 Flash.</sub>
</p>

On AI4AI-Bench, EDL with DeepSeek-V4.1-Flash outscored a single Claude Code session on **7&nbsp;of&nbsp;8 tasks**.

[Paper](https://openreview.net/forum?id=yItsSosC14) · [Code](OpenMLE-Evo/) · [Demo](EDL/README.md#try-it-on-cpu)

### [RSI-Rewardbench](https://frontisai.github.io/RSI-Rewardbench/)

RSI-Rewardbench tests whether a model can predict which of two experiments will work better before running either one. It contains **576 pairs** from real agent runs on 31 benchmarks.

<p align="center">
  <a href="assets/figures/rsi-rewardbench-leaderboard.png"><img src="assets/figures/rsi-rewardbench-leaderboard.png" width="100%" alt="RSI-Rewardbench ranks 16 models on 576 experiment pairs. GPT 6.3 Astra xhigh leads at 66.3% accuracy. On 67 pairs, every model was wrong."></a><br>
  <sub><a href="https://frontisai.github.io/RSI-Rewardbench/#leaderboard">RSI-Rewardbench · Leaderboard</a> · The best of 16 models reached 66.3% accuracy, compared with 44.1% for random guesses.</sub>
</p>

In a separate study on MLE Lite, GPT 6.1 Sol picked one of four Frontis-MA1-35B proposals to run at each step. Compared with running a single proposal directly, this raised the share of valid trials from **51%&nbsp;to&nbsp;83%** within the same 12-hour budget.

[Study](https://frontisai.github.io/RSI-Rewardbench/blog/) · [Code](https://github.com/FrontisAI/RSI-Rewardbench)

## Survey

[**Self-Improving Agents in the Era of Experience**](https://openreview.net/forum?id=IUltZSgLMm) traces how agents use experience to improve on one task and how they learn to improve across tasks. [Reading list](https://github.com/FrontisAI/Awesome-Self-Improving-Agents)

## Getting Started

### Inspect three trials on CPU

This EDL example uses three synthetic Model Soup trials and the Python 3.11+ standard library. It runs locally without a GPU, model weights, or an API key.

```bash
git clone https://github.com/FrontisAI/OpenRSI.git
cd OpenRSI/EDL
PYTHONPATH=ai4ai-bench python3 examples/inspect_trials.py
```

Look at the `outcome` and `new best` columns. Trials 1 and 2 both improve on their parent, but only trial 1 sets a new best. Trial 3 fails evaluation and stays in the history as `invalid`.

### Run a real experiment

The [NatureBench walkthrough](OpenMLE-Evo/benchmarks/naturebench_local_quick/README.md) runs a search on a scientific task using a model endpoint. Start with `--smoke` to generate and evaluate one candidate, then [inspect a longer run](OpenMLE-Evo/benchmarks/naturebench_local_quick/RESULTS.md). The local runner executes model-generated code with your user permissions. Review the [execution environment](OpenMLE-Evo/benchmarks/naturebench_local_quick/README.md#security-boundary) before running it.

### Work on a component

Each component has its own setup instructions. The [release guide](docs/release.md) lists the datasets, model weights, and external services needed for each workflow.

| Module | Where to start |
| --- | --- |
| **Meta-Model** | [Prepare training examples and run SFT](OpenMLE-ERL/SFT/docs/usage.md) · [Train with execution feedback](OpenMLE-ERL/RL/docs/usage.md) |
| **Agent Harness** | [Build and evaluate tasks](OpenMLE-Gym/docs/usage.md) · [Test the sandbox](OpenMLE-Gym/openmle-sandbox/README.md#run-the-titanic-end-to-end-test) · [Explore skills](OpenMLE-Evo/skills/) |
| **Discovery Harness** | [Run OpenMLE-Evo](OpenMLE-Evo/docs/usage.md) · [Validate a run](OpenMLE-Evo/docs/validation.md) · [Reproduce EDL experiments](EDL/README.md#run-an-experiment) |

<a id="contribute"></a>

## Contributing

We welcome new tasks, environments, evaluation methods, and reproductions. [Open an issue](https://github.com/FrontisAI/OpenRSI/issues) with the research question, the setup you used, and how you measured the result.

<a id="citation"></a>

## Citations

Expand a title to copy its BibTeX entry. For OpenMLE Sandbox, cite OpenMLE.

<details>
<summary>OpenMLE · ICLR 2027</summary>

The [OpenMLE](https://openreview.net/forum?id=nSuEq47kb9) entry uses the author list from the [Frontis-MA1 technical report](https://arxiv.org/abs/2607.28568).

```bibtex
@inproceedings{yang2027openmle,
  title={OpenMLE: Training LLMs for Evolutionary Search in Machine Learning
         Engineering},
  author={Junlin Yang and Che Jiang and Yu Fu and Tianwei Luo and Can Ren and
          Weizhi Wang and Kaikai Zhao and Hongyi Liu and Yuxin Zuo and Yuru
          Wang and Yuchen Fan and Kai Tian and Zhenzhao Yuan and Xiaojian Lin
          and Li Sheng and Rushi Qiang and Guoli Jia and Xingtai Lv and Ermo
          Hua and Dianqiao Lei and Youbang Sun and Ning Ding and Bowen Zhou and
          Kaiyan Zhang},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=nSuEq47kb9}
}
```

</details>

<details>
<summary>Frontis-MA1 · Technical report</summary>

```bibtex
@misc{yang2026frontisma1trainingai4aimodel,
  title={Frontis-MA1: Training an AI4AI Model towards Recursive
         Self-Improvement in Machine Learning Engineering},
  author={Junlin Yang and Che Jiang and Yu Fu and Tianwei Luo and Can Ren and
          Weizhi Wang and Kaikai Zhao and Hongyi Liu and Yuxin Zuo and Yuru
          Wang and Yuchen Fan and Kai Tian and Zhenzhao Yuan and Xiaojian Lin
          and Li Sheng and Rushi Qiang and Guoli Jia and Xingtai Lv and Ermo
          Hua and Dianqiao Lei and Youbang Sun and Ning Ding and Bowen Zhou and
          Kaiyan Zhang},
  year={2026},
  eprint={2607.28568},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2607.28568},
}
```

</details>

<details>
<summary>NatureBench · arXiv</summary>

```bibtex
@misc{wang2026naturebenchcodingagentsmatch,
  title={NatureBench: Can Coding Agents Match the Published SOTA of
         Nature-Family Papers?},
  author={Yuru Wang and Lejun Cheng and Yuxin Zuo and Sihang Zeng and Bingxiang
          He and Che Jiang and Junlin Yang and Yuchong Wang and Kaikai Zhao and
          Weifeng Huang and Kai Tian and Zhenzhao Yuan and Jincheng Zhong and
          Weizhi Wang and Ning Ding and Bowen Zhou and Kaiyan Zhang},
  year={2026},
  eprint={2606.24530},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2606.24530},
}
```

</details>

<details>
<summary>EEMA · EMNLP 2026</summary>

```bibtex
@inproceedings{tian-etal-2026-eema,
    title = "{EEMA}: Experience-Evolving Meta Agents for {A}uto{ML}",
    author = "Tian, Kai  and
      Wang, Weizhi  and
      Zhao, Kaikai  and
      Jiang, Che  and
      Yang, Junlin  and
      Yuan, Zhenzhao  and
      Zhong, Jincheng  and
      Jia, Guoli  and
      Wang, Yuru  and
      Long, Xinwei  and
      Ding, Ning  and
      Zhou, Bowen  and
      Zhang, Kaiyan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.873/",
    doi = "10.18653/2026.emnlp-main.873",
    pages = "20188--20212",
    ISBN = "979-8-89176-459-0"
}
```

</details>

<details>
<summary>Evidence-Driven Discovery Loops (EDL) · ICLR 2027</summary>

```bibtex
@inproceedings{fu2027evidence,
  title={Evidence-Driven Discovery Loops for AI-Train-AI: From Trials to Better
         Decisions},
  author={Yu Fu and Weizhi Wang and Che Jiang and Yuru Wang and Junlin Yang and
          Bowen Zhou and Kaiyan Zhang},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=yItsSosC14},
  eprint={2612.26017},
  archivePrefix={arXiv},
  primaryClass={cs.AI}
}
```

</details>

<details>
<summary>Self-Improving Agents in the Era of Experience · Survey</summary>

```bibtex
@article{jiang2026selfimprovingagents,
  title={Self-Improving Agents in the Era of Experience: A Survey of Self- to
         Meta-Evolution},
  author={Che Jiang and Jincheng Zhong and Yu Fu and Kai Tian and Junlin Yang
          and Kaikai Zhao and Yuchong Wang and Tianwei Luo and Weizhi Wang and
          Yuxin Zuo and Guoli Jia and Xingtai Lv and Dianqiao Lei and Sihang
          Zeng and Yuru Wang and Zhenzhao Yuan and Xinwei Long and Ermo Hua and
          Can Ren and Xin Jiang and Shulei Xie and Yuanchun Zheng and Youbang
          Sun and Biqing Qi and Ning Ding and Kaiyan Zhang and Bowen Zhou},
  journal={OpenReview Archive},
  year={2026},
  url={https://openreview.net/pdf?id=IUltZSgLMm}
}
```

</details>

<details>
<summary>RSI-Rewardbench · Dataset</summary>

Please also credit the [source benchmarks](https://github.com/FrontisAI/RSI-Rewardbench/blob/main/data/v1/SOURCES.md) you use.

```bibtex
@misc{frontisai2026rsirewardbench,
  title={{RSI-Rewardbench} v1.0},
  author={{FrontisAI}},
  year={2026},
  howpublished={Dataset},
  url={https://github.com/FrontisAI/RSI-Rewardbench/releases/tag/dataset-v1.0}
}
```

</details>

## ⚖️ License

Original OpenRSI and OpenMLE material in this repository is released under [CC BY-NC 4.0](LICENSE) for attribution-required, non-commercial use. Commercial use is not granted by this license.

Original EDL code is available under the [MIT license](EDL/LICENSE). The [EDL license notes](EDL/README.md#license-and-citation) identify components with separate terms.

Third-party components and dependencies retain their own terms. See [NOTICE](NOTICE).

## Acknowledgements

We thank the communities behind Qwen, SLIME, Ray, SGLang, Megatron-LM, Transformers, MLE-Bench, NatureBench, and the broader executable AI4AI ecosystem.

## Star History

<a href="https://www.star-history.com/?repos=FrontisAI%2FOpenRSI&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=FrontisAI/OpenRSI&type=date&theme=dark&legend=top-left&sealed_token=UWbC_3WnIT3WDncJggzeSTAlJGo18V4FuMpMk_g3mE4bJ4Wf-8gJbcqVJjIIYMkrsCgnZOSiAOdeY7zdVmumjZxTDEMDQ54DVIw7xBdh39hvcZTqtHr76w" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=FrontisAI/OpenRSI&type=date&legend=top-left&sealed_token=UWbC_3WnIT3WDncJggzeSTAlJGo18V4FuMpMk_g3mE4bJ4Wf-8gJbcqVJjIIYMkrsCgnZOSiAOdeY7zdVmumjZxTDEMDQ54DVIw7xBdh39hvcZTqtHr76w" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=FrontisAI/OpenRSI&type=date&legend=top-left&sealed_token=UWbC_3WnIT3WDncJggzeSTAlJGo18V4FuMpMk_g3mE4bJ4Wf-8gJbcqVJjIIYMkrsCgnZOSiAOdeY7zdVmumjZxTDEMDQ54DVIw7xBdh39hvcZTqtHr76w" />
 </picture>
</a>
