<div align="center">

# Learning to Control LLM Agent Harnesses with Offline Reinforcement Learning

<p align="center">
  <a href="https://arxiv.org/abs/2607.05458"><img src="https://img.shields.io/badge/arXiv-2607.05458-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
</p>

<p align="center">
  <a href="#-at-a-glance"><b>At A Glance</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-main-table"><b>Reproducing the Main Table</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <a href="figures/intuition.pdf"><img src="figures/intuition.png" width="900" alt="Offline controller learning and harness execution"></a>
  <br>
  <sub><a href="figures/intuition.pdf">Download figure (PDF with selectable text)</a></sub>
</p>

Code release for **Learning to Control LLM Agent Harnesses with Offline Reinforcement Learning**.

The project treats an agentic harness as an outer-loop control policy over a fixed LLM executor. A lightweight offline RL controller learns when to read, draft, verify, revise, retrieve evidence, and submit by optimizing rubric-grounded trajectory returns rather than changing the underlying LLM.

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | Can offline reinforcement learning choose better harness interventions for LLM agents without changing the base model? |
| **Core method** | The harness is treated as a controllable policy over observation, verification, repair, and reward signals. |
| **Included artifacts** | Synthetic domains, held-out benchmark settings, reward aggregation, detector checks, and main-table reproduction scripts. |
| **Fast validation** | `python examples/anchor_4_reward_aggregator.py` and `python examples/anchor_6_hms_detector.py` |
| **Paper-scale reproduction** | `python examples/running_main_driver.py` plus the main-table analysis scripts. |

## 🧩 Method

The main training routine is an offline advantage-weighted policy update over trajectories collected from a behavior harness.

## ✨ Key Contributions

- **Outer-loop policy learning** for agentic harnesses while keeping the base LLM fixed.
- **Rubric, verifier, format, task, cost, and early-submit terms** in a single reward aggregator.
- **Harness Maturity Score detector** for process behaviors such as verification, revision, and evidence use.
- **Offline Advantage-Weighted policy training** implemented in PyTorch.
- **Reproduction scripts** for synthetic domains and held-out public benchmark settings.

## 🚀 Quick Start

```bash
git clone git@github.com:Hik289/Agentic-RL-harness.git
cd Agentic-RL-harness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/code"
```

Configure the provider:

```bash
cp .env.example .env
$EDITOR .env
source .env
```

Run the API smoke check:

```bash
python examples/anchor_1_api_check.py
```

For offline, no-LLM checks, start with:

```bash
python examples/anchor_4_reward_aggregator.py
python examples/anchor_6_hms_detector.py
```

## 📁 Repository Structure

```text
.
├── code/
│   ├── harness/
│   ├── modules/
│   ├── reward/
│   └── rl/
├── examples/
├── figures/
├── .env.example
├── requirements.txt
└── README.md
```

## 🔧 Configuration

The LLM client reads a general OpenAI-compatible API configuration from the environment:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="<your-api-key>"
export OPENAI_MODEL="gpt-5.4-mini"
export AGENTICRLHARNESS_DATA="./data"
export AGENTICRLHARNESS_RESULTS="./results"
```

Generated data, results, caches, and local `.env` files are ignored by git.

## 🧪 Reproducing the Main Table

Each domain follows `collect -> train -> evaluate`. The driver writes results to `AGENTICRLHARNESS_RESULTS/main_{domain}/results.json`.

```bash
for D in knowledge_work coding research multi_tool long_memory planning; do
  python examples/running_main_driver.py --domain "$D"
done
```

Held-out public benchmark settings:

```bash
python examples/running_main_driver.py \
  --domain tau_bench_retail_v2_heldout \
  --eval_task_ids tau_retail_003,tau_retail_005,tau_retail_011,tau_retail_015 \
  --n_rollouts_collect 20 --n_rollouts_eval 3 --n_eval_seeds 3

python examples/running_main_driver.py \
  --domain agentbench_dbbench \
  --eval_task_ids agentbench_dbbench_003,agentbench_dbbench_007,agentbench_dbbench_012,agentbench_dbbench_017 \
  --n_rollouts_collect 20 --n_rollouts_eval 3 --n_eval_seeds 3

python examples/main_table_analysis.py
```

## 🧮 Hyperparameters

The single source of truth is `code/rl/offline_aw.py::AWConfig`.

| Component | Value |
| :-- | :-: |
| Policy network | 1-hidden-layer MLP, 64 hidden units |
| State dimension | 18 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Epochs / batch size | 20 / 256 |
| AW temperature beta | 0.2 |
| Weight clip | [0.1, 10.0] |
| Entropy coefficient | 0.01 |
| Seeds per domain | 3 |

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{yi2026learningcontrolllmagentharnesses,
  title         = {Learning to Control LLM Agent Harnesses with Offline Reinforcement Learning},
  author        = {Haiwen Yi and Xinyuan Song},
  year          = {2026},
  eprint        = {2607.05458},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.05458}
}
```

## 📜 License

MIT. See [LICENSE](LICENSE).
