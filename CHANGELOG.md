# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/); while the major version is 0, minor versions may change the public interface.

## [Unreleased]

### Added
- `pathwiser sets validate DIR` checks hand-written scenario files, with a guide for contributing human-written evaluation data (`docs/contributing-data.md`) and a Code of Conduct.
- Optional node and last-turn features for the embedding scorers (`--param extra_features=node_last_turn`), several pooled synthetic training sets
  (`--train-extra DIR [DIR ...]`), `--save` to keep fitted scorer weights, and a weighted decision threshold. All are off by default, so existing bundles behave as before.
- Phase A of the synthetic data work (`docs/synthetic-data.md`): a larger synthetic training set and two held-out sets. The pre-registered gate failed, so no model changed.

### Fixed
- `pathwiser engine route` reads request files that start with a UTF-8 byte order mark (Windows PowerShell writes one with `-Encoding utf8`).
- `pathwiser engine route --request -` decodes standard input as UTF-8 and gives a short error for invalid UTF-8.

## [0.1.0] - 2026-12-09

First public version, a **research preview**.

### Added
- **Benchmark pipeline** (`pathwiser benchmark build`, `benchmark records`): a validated dynamic candidate-selection benchmark built from SGD (+SGD-X), STAR, ABCD,
  Banking77, CLINC150 and HWU64, with 50 hard validation checks, leakage-free splits by dialogue and condition family, hard negatives, `no_match` examples
  and provenance for every example. `pathwiser data fetch` downloads the raw data at pinned commits and verifies it against `SHA256SUMS.txt`; a rebuild from
  freshly fetched data is byte-identical.
- **Scorers** (`pathwiser scorers fit`, `pathwiser baselines run`): lexical and TF-IDF baselines, zero-shot sentence-encoder cosine, TF-IDF and embedding
  logistic regression, LightGBM on frozen embeddings, a listwise cross-encoder with a learned "none" logit, and a trainable head on frozen embeddings.
  Scores are stored per candidate and verified by a fingerprint of the scored texts.
- **Decision layer**: threshold rule tuned on validation, score fusion, learned abstention, and leave-one-dataset-out system selection with a preset rule.
- **Evaluation** (`pathwiser report ...`): Top-k, MRR, decision accuracy, `no_match` precision and recall, false routing, calibration, slices for
  seen and unseen conditions and services, cluster-bootstrap intervals and paired differences. The test split is read once.
- **External evaluation sets** `realistic-v1` (344 examples) and `realistic-v2` (434 examples, 36 unseen business contexts, 14 writing styles), written by
  language models and blind-verified by model annotators; not audited by humans.
- **Synthetic scenario machinery** (`pathwiser sets ...`): a business-context taxonomy split by group, personas and deterministic noise, seeded
  specifications, writer and annotator prompts, leakage policy, blind-verification merge and a gate report for synthetic training data.
- **Decision engine** (`pathwiser.engine`, `pathwiser engine ...`): typed requests with strict validation, `Engine.route` and `route_many`, checksummed model
  bundles, a training-free `Engine.zero_shot()`, a downloadable pretrained bundle `engine-v1` with a model card, and `pathwiser engine build|route|pack|fetch`.
- **PyPI package** `pathwiser` (code only; extras `engine`, `train`, `notebooks`, `dev`), built and checked on every push and published from a GitHub release through
  trusted publishing. Without a checkout the research commands use the current directory.

### Results
Decision accuracy of the selected system (fusion of two LightGBM scorers on MiniLM and bge-small embeddings, with a validation-tuned threshold): 0.802 on the
benchmark test split, 0.657 on `realistic-v1`, 0.523 on `realistic-v2`. Accuracy drops a lot on business contexts that differ from the training data.
A pilot of synthetic training scenarios did not pass its preset gate for either learner (`docs/synthetic-data.md`).

### Known limitations
- English only; two to ten candidate conditions per request; scores are relevance scores, not probabilities; no `ambiguous` outcome; no REST service.
- Evaluation sets other than the benchmark are language-model authored and not human-audited.
- Model bundles contain pickled models: load only bundles whose SHA-256 you trust (`SECURITY.md`).
- The effect of the CC BY-SA license of SGD on trained weights is not settled (`MODEL_CARD.md` in the bundle).

[Unreleased]: https://github.com/baranylcn/pathwiser/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/baranylcn/pathwiser/releases/tag/v0.1.0
