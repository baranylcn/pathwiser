# Pathwiser

[![CI](https://github.com/baranylcn/pathwiser/actions/workflows/ci.yml/badge.svg)](https://github.com/baranylcn/pathwiser/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/baranylcn/pathwiser/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Dynamic routing for conversational workflows, with machine learning instead of hand-written conditions.**

A workflow node has several outgoing branches, each described in plain language ("The user wants to cancel an existing order").
Given the conversation, the current message and those descriptions, Pathwiser picks the branch that fits, or abstains (`no_match`)
when none does.

```
score(conversation, node, condition description)  ->  relevance score  ->  route | no_match
```

This is **dynamic candidate selection, not fixed-label intent classification**. The candidate conditions are supplied at inference time and
the model reads their descriptions, so it should work on branches it has never seen. Whether it really does is the research question
behind this repository, and every result below is reported with that in mind.

> **Status: research preview (v0.1).** The data pipeline, scorers, decision layer, evaluation tooling and a Python decision engine
> ([docs/engine.md](https://github.com/baranylcn/pathwiser/blob/main/docs/engine.md)) are implemented and tested. Accuracy on business contexts the models have not seen is still modest
> (see [Results](#results)). A REST service is planned, not built. See [Roadmap](#roadmap).

## Results

Systems are compared on a benchmark built from six public datasets (SGD, STAR, ABCD, Banking77, CLINC150, HWU64; 30,717 test
examples from 19,567 dialogues, conditions and services held out from training) and on two external stress tests of LLM-authored examples from business
contexts none of those datasets cover (`realistic-v1`: 344 examples; `realistic-v2`: 434 examples in 36 unseen contexts and 14 writing styles). Details, slices and intervals: [reports/](https://github.com/baranylcn/pathwiser/tree/main/reports/) and [docs/decision-layer.md](https://github.com/baranylcn/pathwiser/blob/main/docs/decision-layer.md).

| System | Benchmark Top-1 | Benchmark decision acc. | `realistic-v1` Top-1 / decision acc. | `realistic-v2` Top-1 / decision acc. |
|---|---:|---:|---:|---:|
| random | 0.242 | 0.227 | | |
| TF-IDF cosine | 0.588 | 0.559 | 0.307 / | 0.380 / 0.302 |
| MiniLM cosine (zero-shot) | 0.846 | 0.725 | 0.734 / 0.549 | 0.643 / 0.408 |
| MiniLM + LightGBM | 0.875 | 0.783 | 0.759 / 0.605 | 0.658 / 0.525 |
| cross-encoder (CPU budget, 8k examples) | 0.854 | 0.783 | 0.646 / | 0.637 / 0.495 |
| **fusion of two LightGBM scorers (MiniLM, bge-small) + threshold** | **0.888** | **0.802** | **0.792 / 0.657** | **0.693 / 0.523** |

Decision accuracy counts a `no_match` example as correct when the system abstains. Intervals are in the reports; on the external sets they
are about +/-0.05, so differences between the top systems there are not conclusive.

What the results support, and what they do not:

* Frozen sentence embeddings with a small trained scoring layer beat lexical baselines by a wide margin and keep most of their accuracy
  on services and conditions never seen in training.
* The abstention rule is not the bottleneck: calibrated and learned abstention policies did not beat one global threshold. The loss on
  unfamiliar domains is a ranking problem.
* **Accuracy on new business contexts is much lower than on the benchmark** (decision accuracy 0.80 vs 0.52 on `realistic-v2`), and the
  fusion's decision advantage over a single LightGBM scorer shows on the benchmark and `realistic-v1` but not on `realistic-v2`
  ([details](https://github.com/baranylcn/pathwiser/blob/main/docs/decision-layer.md)). Do not expect benchmark numbers on your own workflows yet.
* Both external sets are LLM-authored, blind-verified by model annotators and **not human-audited**.
* The benchmark's `no_match` examples are largely constructed, and non-SGD condition descriptions are unreviewed drafts
  ([dataset card](https://github.com/baranylcn/pathwiser/blob/main/data/processed/v1/DATASET_CARD.md)).

## Install

Python 3.10 or newer.

```bash
pip install "pathwiser[engine]"      # the decision engine: numpy, scikit-learn, sentence-transformers, lightgbm
```

The PyPI package holds the code only. The research pipeline (benchmark, scorers, reports, notebooks, tests) works on the repository's data and
configuration, so use a checkout for it:

```bash
git clone https://github.com/baranylcn/pathwiser
cd pathwiser
pip install -e ".[train]"           # + the embedding scorers and the cross-encoder
pip install -e ".[notebooks]"       # + pandas, matplotlib, jupyter
pip install -e ".[dev]"             # + ruff
```

## Quick start

Three ways to run the decision engine, from the quickest to the most complete ([docs/engine.md](https://github.com/baranylcn/pathwiser/blob/main/docs/engine.md) has the details). All of them need
Python 3.10+ and `pip install "pathwiser[engine]"` (or `pip install -e ".[train]"` in a checkout).

**1. Zero-shot, nothing to download but the sentence encoder.** The cosine similarity between the message and each condition, with a fixed
threshold. A measured baseline and a way to see the interface, not the recommended model: it ignores the conversation, and its decision accuracy
is 0.73 on the benchmark test split and 0.41 on `realistic-v2`.

```python
from pathwiser import Engine

engine = Engine.zero_shot()
result = engine.route(
    conversation_context=[{"role": "assistant", "content": "How can I help you with your order?"}],
    current_message="I don't want this order anymore.",
    current_node={"name": "order_routing", "description": "Determine which operation the user wants on an existing order."},
    conditions=[
        {"id": "cancel_order", "description": "The user wants to cancel an existing order."},
        {"id": "track_order", "description": "The user wants to check the delivery status of an order."},
    ],
)
result.decision, result.selected_condition      # ("route", "cancel_order")
```

From the shell: `pathwiser engine route --zero-shot --request request.json`.

**2. The pretrained bundle** (about 1 MB, the system measured under [Results](#results)). The first call downloads it, checks its SHA-256 and unpacks
it into `models/`; read its [model card](https://github.com/baranylcn/pathwiser/blob/main/docs/engine.md#pretrained-bundles) first, including the license note.

```python
engine = Engine.pretrained()          # or: pathwiser engine fetch engine-v1
```

**3. Build everything yourself** from the public datasets (about 1 GB, a few minutes to download, then about 15 minutes of CPU):

```bash
pathwiser data fetch                          # raw datasets at pinned commits, verified against data/raw/SHA256SUMS.txt
pathwiser benchmark build                     # -> data/processed/v1   (validated benchmark)
pathwiser benchmark records                   # -> data/model/v1       (model-ready records)
pathwiser engine build --out models/engine-v1
```

Reproduction is checked: a benchmark built from freshly fetched data is byte-identical to the one the results were computed on.

## Experiments

The research pipeline runs from the repository root through one command (`pathwiser data fetch` first; the datasets are not redistributed, see
[data/raw/README.md](https://github.com/baranylcn/pathwiser/blob/main/data/raw/README.md)):

```bash
pathwiser benchmark build                    # data/raw + data/curated -> data/processed/v1   (validated benchmark)
pathwiser benchmark records                  # data/processed/v1 -> data/model/v1             (model-ready records)
pathwiser sets build --set realistic_v1      # authored scenarios -> data/model/realistic-v1  (external stress test)
pathwiser sets build --set realistic_v2      # authored scenarios -> data/model/realistic-v2

pathwiser baselines run --all --final        # training-free baselines under the evaluation protocol
pathwiser baselines run --trained            # trained baselines on validation

pathwiser scorers fit --baseline st_lgbm --splits val test --final     # score once, store the scores
pathwiser report dev                         # choose a decision system (validation only)
pathwiser report final                       # evaluate the selected system (reads test once)
pathwiser engine build --out models/engine-v1   # package the selected system for the engine
```

`pathwiser --help` lists every command. The evaluation rules behind these commands (test is read once, external sets are never used to
tune) are in [docs/evaluation-protocol.md](https://github.com/baranylcn/pathwiser/blob/main/docs/evaluation-protocol.md).

## Repository layout

```
pathwiser/
  benchmark/    raw datasets -> validated routing benchmark -> model-ready records
  storage/      dataset loading, content hashing, persistent score store
  scorers/      lexical, embedding, LightGBM, logistic-regression and cross-encoder scorers
  decision/     threshold rule, score fusion, learned abstention, system selection
  engine/       typed requests, model bundles and the decision engine (`Engine.route`)
  evaluation/   metrics and cluster-bootstrap statistics shared by every model
  reports/      baseline, external-set, final and encoder-comparison reports
  synth/        synthetic scenario data: taxonomy, personas, noise, specifications, checks, blind verification
  cli.py        the `pathwiser` command
configs/        dataset configuration (versioned input of the pipeline)
data/           raw -> processed -> model, authored scenarios and condition descriptions (see data/README.md)
docs/           pipeline, evaluation protocol, decision layer, evaluation sets, synthetic data
notebooks/      data analysis and baseline analysis (import the package, contain no logic)
reports/        results of tracked runs (small JSON and summary.md)
tests/          unit and end-to-end tests
```

## Documentation

| | |
|---|---|
| [docs/dataset-pipeline.md](https://github.com/baranylcn/pathwiser/blob/main/docs/dataset-pipeline.md) | the two deterministic data stages and their guarantees |
| [docs/evaluation-protocol.md](https://github.com/baranylcn/pathwiser/blob/main/docs/evaluation-protocol.md) | splits, metrics, slices, what may and may not be tuned |
| [docs/engine.md](https://github.com/baranylcn/pathwiser/blob/main/docs/engine.md) | the Python decision engine: request, result, errors, bundles |
| [docs/decision-layer.md](https://github.com/baranylcn/pathwiser/blob/main/docs/decision-layer.md) | route / no_match policies, selection, results |
| [docs/realistic-eval-set.md](https://github.com/baranylcn/pathwiser/blob/main/docs/realistic-eval-set.md) | the external stress test `realistic-v1` and its limits |
| [docs/synthetic-data.md](https://github.com/baranylcn/pathwiser/blob/main/docs/synthetic-data.md) | synthetic scenario design and the evaluation set `realistic-v2` |
| [data/README.md](https://github.com/baranylcn/pathwiser/blob/main/data/README.md) | what lives where under `data/` |

## Roadmap

1. A learner that can use diverse training data. Synthetic scenarios (a 164-scenario pilot and a larger 282-scenario set, with node and last-turn features) did not
   help the frozen-embedding LightGBM scorer past a pre-registered gate and moved a trainable head on frozen embeddings only within noise ([docs/synthetic-data.md](https://github.com/baranylcn/pathwiser/blob/main/docs/synthetic-data.md));
   on business groups the model has never seen the decision accuracy stays at 0.52 to 0.57, so end-to-end fine-tuning is the open question.
2. Human audit of a sample of the LLM-authored sets.
3. A REST service around the engine, with batch endpoints and health checks.
4. `ambiguous` decisions and calibrated confidences.

## Contributing, security and citation

- [CONTRIBUTING.md](https://github.com/baranylcn/pathwiser/blob/main/CONTRIBUTING.md): the checks, the commit style and how a release is made.
- [CODE_OF_CONDUCT.md](https://github.com/baranylcn/pathwiser/blob/main/CODE_OF_CONDUCT.md): how we work together.
- [docs/contributing-data.md](https://github.com/baranylcn/pathwiser/blob/main/docs/contributing-data.md): add human-written evaluation scenarios, the most useful contribution right now.
- [CHANGELOG.md](https://github.com/baranylcn/pathwiser/blob/main/CHANGELOG.md): what changed.
- [SECURITY.md](https://github.com/baranylcn/pathwiser/blob/main/SECURITY.md): report a vulnerability (model bundles are pickles; load only bundles you trust).
- [CITATION.cff](https://github.com/baranylcn/pathwiser/blob/main/CITATION.cff): how to cite Pathwiser (GitHub shows a "Cite this repository" button).

## License

Code: [MIT](https://github.com/baranylcn/pathwiser/blob/main/LICENSE). The datasets keep the licenses of their sources, listed in [data/raw/README.md](https://github.com/baranylcn/pathwiser/blob/main/data/raw/README.md); note that
SGD is CC BY-SA 4.0 (share-alike).
