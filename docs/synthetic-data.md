# Synthetic scenario data: design

Status: the evaluation set `realistic-v2` is built and blind-verified (results below). Generating training data with the same
machinery has not started. The acceptance criteria below were fixed before any data was generated.

Commands: `pathwiser sets specs` (sample specifications), `pathwiser sets prompt` (generation prompt), `pathwiser sets check`
(conformance of generated scenarios), `pathwiser sets verify` (blind annotations to a verification record), `pathwiser sets build`
(evaluation set from authored scenarios).

## Why

The benchmark's training split has 88,790 examples but only **302 distinct conditions in 62 families**. The central research question is
generalisation to conditions never seen in training, and the model sees each condition text ~290 times. Models lose 11-21 Top-1 points on
the LLM-authored stress test `realistic-v1`. The lever is condition diversity (many scenarios, few examples each), not example count.

## Units and splits

* **Taxonomy** (`data/curated/synth/taxonomy_v1.json`): 33 groups x 6 domains = 198 business contexts. A *domain* is a specific business
  context (e.g. `dairy_cooperative`), a *group* an industry cluster (e.g. `agriculture`).
* **Blocklist.** Nothing may reuse a benchmark topic (restaurants, hotels, flights, trains, buses, rental cars, ride sharing, movies, music,
  events, banks/cards/payments, weather, calendar/alarms, messaging, apartments/homes, doctor visits, order/shipping/subscription/account
  support, small talk, ...) or one of the 65 business contexts of `realistic-v1`. Groups that are adjacent to those are flagged `near`.
* **Splits are made by group**, never by example or by domain inside a group: `eval_v2` (6 groups), `synth_test` (3), `synth_val` (3), `train`
  (the rest). Only `far` groups can be eval/test/val; `near` groups are training only. A split is fixed by a seeded shuffle and stored in the file.
* `realistic-v1` stays out of every training set until `realistic-v2` has been measured.

## Scenario and example specification (made by code, not by the LLM)

A scenario = workflow node + k candidate conditions (k from 2 to 10, benchmark-like) + ~5 examples. A **sampler** fixes, with a seed:
domain, node archetype (`intent_router`, `triage`, `confirmation`, `post_answer_followup`, `slot_answer_type`, `handoff`), k, condition
description style (imperative, "the user wants ...", question, long with examples, internal jargon), and per example: gold condition (a letter),
`no_match` kind (`sibling_removed`, `in_domain_uncovered`, `oos`; ~22% of examples), context kind (none / first turn / later turn),
whether the context decides the label, difficulty tags (indirect, negation, distractor), persona and noise.
The LLM only writes text for a given spec. Labels are correct by construction (the message is written for a chosen condition).

## Personas and noise

Persona = how a person writes. Noise = character-level damage applied **by code** afterwards (deterministic, seeded), because an LLM's
imitation of typos does not look like real typing errors. The clean persona text is kept in `meta.clean_message`.

| | seen in training | held out (evaluation and `synth_test` only) |
|---|---|---|
| Personas | neutral, formal, casual, frustrated, anxious, confused, hinting (indirect), lay description, jargon, multi-topic | slang_heavy (colloquial, mild profanity, no hate), rambling_polite (long, tangents), non_native (L2 grammar), fragment_texter |
| Noise | none, keyboard typos, no punctuation / lower case | text speak (u, 2day, tmrw, pls), autocorrect-style word swaps |

About half of the examples are plain neutral/casual with no noise; extreme styles are a minority, otherwise the data becomes a caricature.
Held-out styles never appear in `train`, so style generalisation is measurable (slices `persona:*`, `style_split:seen|heldout`).
Language is a field (`meta.language = "en"`); Turkish and other languages are a later, separate step with native generation (not translation).

## Quality control

1. Structural validation (same hard checks as `realistic-v1`) plus: sibling_removed needs an existing removed condition and a near sibling left;
   persona/noise tags must match the spec.
2. **Blind verification by two independent annotators** that did not write the data (anonymous ids, shuffled items, reversed candidate order in one
   pass, no labels). The generator and the verifiers are different models. Items on which an annotator disagrees with the intended label are
   adjudicated: rewritten (and re-verified) or dropped, never silently kept.
3. Leakage: no exact duplicate message or condition against the benchmark or `realistic-v1`; TF-IDF near-duplicate messages (cosine >= 0.8)
   and condition embedding near-duplicates (cosine >= 0.9) are listed and resolved.
4. Shortcut probes (as notebook 01): gold-position and length bias, accuracy of the lexical baselines (must be clearly above chance but far from solved).
5. Distribution report: domains/groups, k, no_match kinds, context kinds, personas, noise, tags against the plan.

## Acceptance criteria for `realistic-v2` (fixed in advance)

* >= 75 scenarios from `eval_v2` groups only, >= 350 examples, 4 held-out personas present with >= 30 examples each.
* First-round blind agreement of both annotators with the intended label >= 96%; every disagreement resolved by rewrite or drop.
* Zero exact leakage; every near-duplicate flag resolved.
* Not called "gold" unless a human audit is recorded (`human_audited` in the manifest).
* It is an evaluation set: never used to fit, tune or select. It is read only after the method to be evaluated is fixed.

## Limits stated up front

LLM-authored text, even with many personas, is not human text; the human-written benchmark stays the reality anchor (a gain on synthetic
sets that hurts the benchmark is not a gain). Simulated slang is not real slang. Annotator agreement measures consistency, not truth.

---

# Results: `realistic-v2` (Phase 0, built 2026-11-21)

Build: `pathwiser sets build --set realistic_v2` from `data/curated/realistic_v2/` (specs, authored scenarios, blind-verification record,
dropped examples) to `data/model/realistic-v2/` (`test.jsonl`, `manifest.json`). It is an evaluation set: never used to fit, tune or select.

| | |
|---|---|
| Size | **434 examples** in 80 scenarios (342 route, 92 `no_match`: 39 sibling_removed, 36 in_domain_uncovered, 17 oos) |
| Domains | 36 business contexts in 6 groups that are in no training split: arts_culture, community_religion, construction_trades, energy_industry, media_production, space_defense |
| Candidate set size | 2: 50, 3: 105, 4: 114, 5: 68, 6: 37, 7: 20, 8: 18, 9: 2, 10: 20 |
| Archetypes (scenarios) | intent_router 40, slot_answer_type 10, confirmation 8, post_answer_followup 8, triage 8, handoff 6 |
| Context | none 144, first turn 122, later turn 168; tags: indirect 89, context_dependent 79, distractor 32, negation 15 |
| Personas | 14 (neutral 83 ... jargon 9); held-out styles: slang_heavy 38, non_native 38, fragment_texter 38, rambling_polite 37; 157 examples (36%) carry a held-out persona or noise |
| Noise planned -> applied | keyboard typos 86/86, no punctuation 79 -> 73, text speak 27 -> 15, autocorrect 9 -> 6 (a message with nothing to abbreviate or swap stays clean; the applied noise is what is recorded) |
| Generator | claude-opus (one subagent per batch of <= 10 specifications; it saw only its own specification) |
| Annotators | two blind passes by claude-sonnet-5-5 (different prompt wording, reversed candidate order in pass B) |

## Acceptance criteria (fixed before generation) - all met

>= 75 scenarios, >= 350 examples, >= 30 examples for each held-out persona, zero exact leakage, no unresolved near-duplicate, every example
blind-verified, every disagreement resolved by rewrite or drop. Leakage was checked against 130,472 benchmark / `realistic-v1` messages and 1,065
conditions (exact, TF-IDF cosine >= 0.8, embedding cosine >= 0.9): no hit remains.

## Adjudication history (kept in the repository)

* **Round 1:** 436 examples written. Both annotators equal to the intended label on 426 (**97.7%**; passes 98.9% and 98.4%). All 342 route examples
  agreed; all 10 disagreements were `no_match` examples (6 sibling_removed, 3 in_domain_uncovered, 1 oos). Original texts: `adjudication_original.json`.
* **Round 2:** all 10 were rewritten (or, for one scenario, a condition made explicit); 14 examples re-annotated by two fresh passes: 11 agreed.
* **Round 3:** one of the three remaining was rewritten again and then agreed. Two examples stayed contested after two to three rewrites and were
  **dropped** (`dropped.json`, with the reason): a binary "live staff or continue with the bot" node, and a three-option node in which annotators
  read every answer without information, including "I don't know", as "declines to share". Example ids of the other examples did not change.
* Also resolved before verification: one near-duplicate message (a generic refusal that CLINC150 contains) and one condition text that two scenarios shared.
* The checker found a real bug on the way: dropping examples with `zip()` could silently truncate a scenario that did not match its specification.
  Fixed and covered by a regression test.

## Shortcut probes

No gold-position bias (positions follow the uniform shuffle), no length bias (gold is the longest candidate 38.0% vs 37.3% expected, shortest 38.0% vs 39.1%;
always choosing the longest = 0.251, chance 0.257), low word overlap between message and gold condition (0.047 vs 0.032 for the others).
Training-free difficulty (Top-1): lexical 0.401, TF-IDF 0.380, MiniLM zero-shot cosine 0.643 (`realistic-v1`: 0.343 / 0.307 / 0.734); trained TF-IDF + LR 0.439,
the 8,000-example cross-encoder 0.637.

## What this set does not show

* It is **not human-audited** (`human_audited: false`) and must not be called gold. Annotator agreement is agreement between two passes of the same model
  family; it measures consistency, not truth. Independence from the generator (Opus) is kept, independence between the two passes is weaker than with two
  different models (the instruction was to use Sonnet 5.5 only).
* **Selection toward agreeable examples.** Examples were repaired or dropped until Sonnet-family annotators agreed. Genuine human ambiguity, especially in
  `sibling_removed` and `in_domain_uncovered` cases, is therefore under-represented, and the set may be easier for models than real traffic. The two dropped
  examples are both of that kind.
* **Stereotyped style.** LLM slang is repetitive ("freaking" occurs in 14 messages); simulated slang is not real slang. Noise is character-level and mild.
* Per-slice numbers rest on 17 to 60 examples; report intervals (scenario-bootstrap), not point values.
* **Scored:** the fixed systems were evaluated on it without any change; results and their interpretation are in [decision-layer.md](decision-layer.md) (selected system: Top-1 0.693, decision accuracy 0.523).

---

# Training data: design and gate (fixed before generation)

The central finding behind this section: on business contexts the models have never seen, the selected system routes correctly on 69% of
route examples (`realistic-v2`) against 89% on the benchmark, and a trained scoring layer barely improves the ranking of a zero-shot encoder
there (Top-1 0.658 vs 0.643). The benchmark teaches 302 distinct conditions. The lever is condition and context diversity, so the training
data consists of many scenarios with few examples each.

## What is added to the machinery

* **Taxonomy v1.1.** The 21 training groups grew from 6 to 12 business contexts each, and five training-only `extension` groups were added
  (beauty and wellness, waste services, cleaning services, wholesale markets, landscaping): 294 training contexts instead of 126. The held-out groups
  (`eval_v2`, `synth_val`, `synth_test`) and their domains are frozen (a test pins their hash). No new context reuses a benchmark topic or a
  `realistic-v1` context, and the closest new context to a held-out one has a TF-IDF cosine of 0.49 (a test caps it at 0.6).
* **Three more seen personas**: `voice_transcript` (speech as a voice assistant transcribes it), `email_style` (short business email) and
  `emoji_chatty`. They are close to no held-out style (`fragment_texter`, `slang_heavy`, `rambling_polite`, `non_native`), which stay out of training.
* **Variety rules in the writer prompt** (`--profile train`): varied openers, domain vocabulary, distinct names and amounts, condition wording that
  differs inside a scenario.
* **Leakage policy `drop`.** A training or validation set loses every example that matches a protected text (benchmark validation and test,
  `realistic-v1`, `realistic-v2`, the synthetic validation set) exactly or nearly, and every scenario with such a condition, instead of
  asking for a manual fix. The counts are in the manifest.
* **Mixing** (`pathwiser scorers fit --train-extra DIR`): the synthetic examples are always part of the training sample and carry a chosen share of the
  total training weight; `--train-extra-fraction` keeps a nested subset of scenarios (25% is contained in 50%), which gives learning-curve points.

## Sets

| Set | Source | Use |
|---|---|---|
| `synth-val-v1` | 40 scenarios from the 3 `synth_val` groups (18 contexts), seen styles only | gate: gain on held-out business groups; never fitted |
| `synth-train-pilot-v1` | 150 scenarios from the 26 training groups, one scenario per context at most, seen styles only | training |

Writer: Claude Sonnet 5.5 (one subagent per batch of at most 10 specifications, which sees only its own batch). Annotators: two blind passes by
Claude Sonnet 5.5 with different wording and reversed candidate order in pass B. The writer and the annotators therefore share a model, and
`realistic-v1` was also written by Sonnet 5.5, so it is not independent of this training data in that respect; `realistic-v2` was written by a
different model (Opus). Held-out personas, noise and business groups are the safeguards, not model independence.

## Quality control of a training set

Specification conformance (`pathwiser sets check`), blind verification of every example (pass A and pass B), examples on which an annotator
disagrees are dropped (not rewritten, which keeps the set simple, but biases it towards agreeable examples; the dropped share by label kind is
reported), leakage policy above, shortcut probes. Acceptance (`criteria: synthetic`): enough scenarios, no held-out style, no leakage left, every
example verified with all passes agreeing, first-round agreement of at least 95%.

## Gate (fixed before generation)

The same scorer (`st_lgbm`) is trained on the benchmark alone (reference) and on the benchmark plus 25%, 50% and 100% of the pilot scenarios
(`--train-extra-share 0.2`). The largest candidate passes the gate only if all of the following hold (`pathwiser report gate`; the rule is in
`pathwiser/reports/gate.py`):

1. Top-1 on `synth-val-v1` is above the reference (point estimate; the scenario-bootstrap interval is reported).
2. Top-1 on `synth-val-v1` never falls by more than 0.005 from one candidate to the next larger one.
3. Benchmark validation Top-1 is at least the reference minus 0.005.
4. Benchmark validation unseen-service Top-1 is at least the reference minus 0.01.

The benchmark test split and `realistic-v1` / `realistic-v2` are not read for the gate. They are read at most twice for the synthetic-data work
(after the pilot and after a scale-up), every read is documented, and nothing is changed between reads because of them. `realistic-v1` and
`realistic-v2` are never used for training.

# Results: synthetic training data pilot (built and gated 2026-11-22)

## What was built

| | `synth-val-v1` | `synth-train-pilot-v1` |
|---|---:|---:|
| Scenarios / examples | 38 / 200 | 164 / 858 |
| Business contexts / groups | 18 / 3 (held-out groups) | 164 / 26 (training groups, one scenario per context) |
| Distinct condition texts | 197 | 787 (the benchmark training split has 302) |
| `no_match` | 42 (20 uncovered, 15 sibling removed, 7 out of scope) | 176 (62 uncovered, 76 sibling removed, 38 out of scope) |
| Context none / first turn / later turn | 74 / 56 / 70 | 322 / 233 / 303 |
| Personas | 13 seen personas, no held-out style | 13 seen personas, no held-out style |
| Blind agreement, first round | 99.0% (202 annotated, 2 dropped) | 99.1% (866 annotated, 8 dropped) |
| Acceptance (`criteria: synthetic`) | all met | all met |

How it came about, including the corrections:

* The leakage policy removed 2 of 40 validation scenarios and 16 of the first 150 training scenarios. Stock conditions of follow-up, slot-reply and handoff nodes
  ("Request more detail", "Dispute the answer", "Pick an offered option") equal conditions of `realistic-v2` or the benchmark. Dropping them would have thinned
  those archetypes, so 30 replacement scenarios (`tp_150` to `tp_179`) were written with an added writer rule that forbids such stock labels and with the
  business contexts of the first round excluded. The first 150 scenarios were written without that rule; this is recorded in `generation.json`.
* Contested examples were dropped, not rewritten: 2 of 202 for validation and 8 of 866 for the pilot. Six of those eight are `no_match` examples, so the set leans
  slightly towards what annotators agree on.
* Writer and annotators are the same model (Claude Sonnet 5.5). Agreement of 99% shows that the labels are consistent for that model family, which is weaker
  evidence than the 97.7% of `realistic-v2`, whose writer was a different model.

## Gate (`reports/synthetic/v1/gate_synth_val_st_lgbm.md`)

Same scorer (`st_lgbm`), trained on the benchmark alone and on the benchmark plus a nested 25%, 50% and 100% of the pilot scenarios, the synthetic examples
carrying 20% of the training weight.

| | benchmark validation Top-1 | validation unseen-service Top-1 | `synth-val-v1` Top-1 | difference to reference | `synth-val-v1` decision acc. |
|---|---:|---:|---:|---|---:|
| reference | 0.893 | 0.902 | 0.683 [0.608, 0.758] | | 0.530 |
| + 25% (41 scenarios) | 0.889 | 0.892 | 0.683 | 0.000 [-0.037, 0.033] | 0.505 |
| + 50% (82 scenarios) | 0.888 | 0.891 | 0.665 | -0.019 [-0.056, 0.019] | 0.500 |
| + 100% (164 scenarios) | 0.888 | 0.893 | 0.690 | +0.006 [-0.013, 0.026] | 0.545 |

**The gate failed.** The learning curve is not monotone (0.683, 0.665, 0.690), and benchmark validation Top-1 fell by 0.0051, just beyond the allowed 0.005.
The point estimate of the full pilot is above the reference, which is the weakest possible reading of the first condition: the difference is +0.006 with an interval
of [-0.013, 0.026]. Per the rule fixed in advance, the data was not scaled up.

An exploratory run outside the gate (not used for any decision): the full pilot with 50% of the training weight gives validation Top-1 0.879 (-0.014) and
`synth-val-v1` Top-1 0.683 (no change). More weight on the synthetic data costs benchmark accuracy and gains nothing on the held-out business groups.

## What this does and does not say

* For this scorer, 858 examples with 787 distinct conditions did not improve ranking on unseen business groups. `st_lgbm` works on frozen-embedding pair
  features (cosine, product, absolute difference) and learns from them a mapping that depends on the benchmark's distribution. A pilot of this size does not shift it.
* The test has limited power. `synth-val-v1` has 38 scenarios, and the interval of a Top-1 difference is about +/-0.03 to +/-0.05. An effect of a few points
  cannot be excluded; an effect of ten points is unlikely.
* It does not show that diverse data cannot help. It shows that this learner, at this data size, cannot use it. A model that is fine-tuned end to end (a cross-encoder or
  a bi-encoder with a listwise loss) could, and has not been tested. The realistic sets were not read for this work.
* The data and the machinery stay in the repository (taxonomy v1.1, personas, leakage policy, mixing, gate), so the same pilot can be re-run against a better learner
  without regenerating anything.

## Second learner: a trainable head on frozen embeddings

The tree model cannot reshape the similarity it works with, so the obvious follow-up was a learner that can: `st_head` (`pathwiser/scorers/embedding_head.py`), a small MLP over
the frozen embeddings (message times condition, absolute difference, context times condition and a few scalars) trained with a listwise softmax over the candidates
and one learned "none" logit. Its hyper-parameters were fixed before the run and never tuned on `synth-val-v1`; the gate rule is the same
(`reports/synthetic/v1/gate_synth_val_st_head.md`).

| `st_head` | benchmark validation Top-1 | validation unseen-service Top-1 | `synth-val-v1` Top-1 | difference to reference | `synth-val-v1` decision acc. |
|---|---:|---:|---:|---|---:|
| reference | 0.876 | 0.877 | 0.601 [0.512, 0.686] | | 0.460 |
| + 25% (41 scenarios) | 0.863 | 0.856 | 0.608 | +0.006 [-0.038, 0.055] | 0.480 |
| + 50% (82 scenarios) | 0.868 | 0.862 | 0.608 | +0.006 [-0.044, 0.058] | 0.485 |
| + 100% (164 scenarios) | 0.870 | 0.874 | 0.620 | +0.019 [-0.031, 0.065] | 0.490 |

**The gate failed again, but for a different reason.** The learning curve is monotone and the gain on the held-out groups has the right sign (+0.019 Top-1, +0.030
decision accuracy, lower false routing), but benchmark validation Top-1 fell by 0.0053, just beyond the allowed 0.005, and every interval of the
gain contains zero. By the preset rule the data is not scaled up.

What to take from the two learners together:

* Direction: with the tree model the pilot did nothing (+0.006), with a learner that can use it the sign is positive and larger (+0.019). Both are inside the noise of a
  38-scenario validation set, so this is a hint and not a result.
* The head is a weaker scorer than the tree model on its own (`synth-val-v1` Top-1 0.601 against 0.683, benchmark validation 0.876 against 0.893), so improving it would
  not by itself beat the system that is already in use. The decision engine therefore keeps the selected fusion of two LightGBM scorers.
* What would settle the question: a stronger learner (end-to-end fine-tuning, which needs a GPU) and a larger held-out validation set, so that a gain of a few points can be
  told from noise.

# Phase A: scale-up and node features (plan and gate, fixed before generation, 2026-12-09)

Why. On `realistic-v2` the selected system decides correctly on 52% of the examples (target for the project: 0.80 on unseen business contexts). An error
breakdown from stored scores (not part of any gate) found three things: the global threshold abstains on 35% of `realistic-v2` against 18% on validation, the
workflow node is not an input of any scorer (the training data has 19 distinct nodes in 88,790 examples, so nothing could be learned from it anyway), and
conditions that depend on the previous assistant turn ("Say the answer is wrong") are the weakest. Phase A tests whether more varied data, node and last-turn
features and a threshold tuned on varied domains close part of the gap. No human is involved; every label is model-written and model-verified.

| Set | Source | Scenarios / examples (planned) | Use |
|---|---|---:|---|
| `synth-train-v2` | 26 training groups, all 294 contexts, new seed | 300 / 1,613 | training, together with `synth-train-pilot-v1` |
| `synth-val-v2` | the 3 `synth_val` groups, new seed | 60 / 321 | development (pooled with `synth-val-v1`), never fitted |
| `synth-test-v1` | the 3 `synth_test` groups, never read before | 80 / 423 | confirmation, read once |

Writer and annotators as for the pilot (Claude Sonnet 5.5 subagents, two blind passes, same acceptance criteria and leakage policy). All three sets use seen
styles only.

Candidates (all fixed here). Features: **F0** (the current 776 features) and **F1** (F0 plus six scalars: cosine of the node text with the condition and with the
message, with the context, the same node-condition cosine relative to the other candidates, cosine of the last context turn with the condition, and of the message
with the last context turn). Data: **D0** benchmark only, **D1a** benchmark + pilot + `synth-train-v2` at 20% of the training weight, **D1b** the same at 40%.
Learner `st_lgbm` on MiniLM, parameters unchanged. The reference is F0 with D0.

Gate on the pooled development sets (`synth-val-v1` and `synth-val-v2`, about 98 scenarios): the best candidate passes only if its Top-1 is at least **+0.03**
above the reference, benchmark validation Top-1 is at least the reference minus 0.005 and validation unseen-service Top-1 at least the reference minus 0.01.
The candidate with the highest pooled Top-1 that meets the two benchmark conditions is the one tested. If the gate fails, nothing is scaled further and the
result is reported as it is. If it passes, the same configuration is refitted on bge-small, fused as before, and the result is confirmed once on `synth-test-v1`
(the point estimate of the gain must be positive).

Decision layer (fixed here): **T0** the threshold tuned on benchmark validation (current) against **T1** a threshold tuned on benchmark validation plus the
two synthetic validation sets, the synthetic examples carrying 30% of the tuning weight. T1 is used only if it is not worse than T0 on `synth-test-v1` and
the benchmark test split; its tuning data excludes `synth-test-v1`.

Reads of protected sets. `realistic-v1`, `realistic-v2` and the benchmark test split are read once for this phase, after the choice above is final, and never
used for training, tuning or selection. The comparison count is stated with the result: six data and feature candidates, two thresholds, two encoders.

## Phase A results (2026-12-10): the gate failed, nothing was adopted

Data actually built (same acceptance criteria as the pilot; first-round agreement of the two blind passes with the intended label in brackets):
`synth-train-v2` 1,484 examples from 282 scenarios (98.3%), `synth-val-v2` 284 from 54 (98.4%), `synth-test-v1` 401 from 77 (99.3%). The sets are smaller than planned
because examples on which a pass disagreed with the intended label were dropped (28, 5 and 3 examples) and the leakage policy removed examples that repeated or nearly
repeated reference texts (101, 32 and 19 examples). `synth-test-v1` is the one set that contains held-out personas and noise (they are evaluation-only styles), so its acceptance check allows them.

Gate on the pooled development sets (484 examples, 95% scenario-bootstrap interval for the Top-1 difference to the reference; the threshold comes from benchmark
validation). Reference: F0 with D0, refitted and identical to the stored `st_lgbm` scores.

| Candidate | Benchmark val Top-1 | unseen-service Top-1 | Pooled dev Top-1 | Difference to reference | Meets the two benchmark conditions |
|---|---:|---:|---:|---|---|
| reference (F0, D0) | 0.893 | 0.902 | 0.702 | | |
| F1, D0 | 0.894 | 0.906 | 0.696 | -0.005 [-0.026, +0.016] | yes |
| F0, D1a (20%) | 0.884 | 0.890 | 0.717 | +0.016 [-0.008, +0.040] | no |
| F0, D1b (40%) | 0.876 | 0.880 | 0.707 | +0.005 [-0.018, +0.029] | no |
| F1, D1a (20%) | 0.885 | 0.890 | 0.709 | +0.008 [-0.018, +0.035] | no |
| F1, D1b (40%) | 0.879 | 0.884 | 0.717 | +0.016 [-0.008, +0.039] | no |

Verdict: **the gate fails**. No candidate reaches +0.03. The only candidate that stays within the benchmark limits is F1 with benchmark data alone, and it is not
better than the reference (-0.005). Every candidate that trains on synthetic data gains at most 1.6 points on the pooled development sets (the intervals include
zero) and loses 0.8 to 1.7 points on benchmark validation. So the node and last-turn features do nothing when the training data has no varied nodes, and the
synthetic data does not pay for what it costs on the benchmark. As the plan states, nothing was scaled further: no bge-small refit of a candidate, no fusion, no
confirmation read of `synth-test-v1` for a candidate, no engine bundle. The comparison count is six data and feature settings (including the reference), two
thresholds and one encoder pair (the encoders were not varied).

Threshold (T0 against T1, fusion of the selected system fixed): T1 tuned on benchmark validation plus both synthetic validation sets with the synthetic examples at
30% of the weight moves the threshold from -0.648 to -0.635 and changes nothing measurable.

| Set | T0 decision accuracy | T1 decision accuracy | Abstain rate T0 / T1 |
|---|---:|---:|---|
| `synth-test-v1` (read once) | 0.569 | 0.569 | 0.299 / 0.299 |
| benchmark test | 0.8016 | 0.8015 | 0.192 / 0.194 |

T1 is not better, so the current threshold stays. The threshold is not the bottleneck: the earlier oracle experiment on `realistic-v2` showed that even the best
single global threshold only moves decision accuracy from 0.523 to 0.565.

What `synth-test-v1` adds, for the system that is already shipped (not a candidate): on three business groups the system has never seen, MiniLM scorer Top-1 is
0.702, bge-small scorer Top-1 0.660, and the fused system with the global threshold decides correctly on 0.569 of the examples with a false-routing rate of
0.249. This agrees with `realistic-v2` (0.523), so the earlier numbers were not an artefact of that one set. `realistic-v1` and `realistic-v2` were not read again,
because no new model was selected; the benchmark test split was read once more, only for the threshold comparison above.

Limits. All labels are model-written and verified by two passes of the same model family, with no human audit, so these sets measure agreement with that
authoring, not with people. The gate used about 98 development scenarios, so differences of two or three points cannot be told from noise; the failed gate is
evidence that the gain is small, not that it is exactly zero. The synthetic data comes from one writer model.

Where this leaves the 0.80 target on unseen business contexts. With frozen encoders and tree models on CPU the measured decision accuracy is 0.52 to 0.57 and
Top-1 is about 0.70, and the gold condition is in the top two for about 90%. The two untested ways forward are fine-tuning a cross-encoder (a large CPU cost, and it
would train on the same limited data) and an inference-time language-model fallback for low-confidence cases (which the project principles allow only when
justified by experiments, and which adds a dependency to the library).
