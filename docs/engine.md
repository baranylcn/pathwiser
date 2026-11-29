# Decision engine

`pathwiser.engine` turns a request (conversation, workflow node, candidate conditions) into a decision: the condition that fits, or `no_match`.
It wraps the scorers and the decision layer of the research code behind one typed Python interface and one command line.

> **Research preview.** The decision rule and its limits are documented in [decision-layer.md](decision-layer.md). On new business contexts the
> selected system routes correctly about 69% of the time and decides correctly about 52% of the time (`realistic-v2`); do not treat a decision as
> ground truth, and keep deterministic rules where they are more reliable.

## Quick start

```bash
pip install -e ".[train]"                       # numpy, scikit-learn, sentence-transformers, lightgbm
pathwiser engine build --out models/engine-v1   # fits the selected system on the benchmark (needs data/model/v1, see data/README.md)
```

```python
from pathwiser import Engine

engine = Engine.load("models/engine-v1")
result = engine.route(
    conversation_context=[{"role": "assistant", "content": "How can I help you with your order?"}],
    current_message="I don't want this order anymore.",
    current_node={"name": "order_routing", "description": "Determine which operation the user wants on an existing order."},
    conditions=[
        {"id": "cancel_order", "description": "The user wants to cancel an existing order."},
        {"id": "track_order", "description": "The user wants to check the delivery status of an order."},
        {"id": "return_order", "description": "The user wants to return an order that has already been delivered."},
    ],
)
result.decision             # "route"
result.selected_condition   # "cancel_order"
result.to_dict()            # the JSON shape below
```

From the shell: `pathwiser engine route --bundle models/engine-v1 --request request.json` (use `--request -` for standard input).

## Request

| Field | Type | Notes |
|---|---|---|
| `conversation_context` | list of `{"role": "user" or "assistant", "content": str}` | optional; the newest 6 turns within 160 words are used |
| `current_message` | str | required, at most 20,000 characters |
| `current_node` | `{"name": str, "description": str}` | optional; a generic node is used when missing |
| `conditions` | list of `{"id": str, "description": str}` | required, **2 to 10** entries, unique ids, distinct descriptions |

Condition ids are returned to you and never shown to the model: it reads the descriptions. Their order does not change the scores.
Typed equivalents (`RouteRequest`, `Turn`, `Node`, `Condition`) are exported from `pathwiser.engine`.

A single candidate is refused: with nothing to rank, the question is a threshold or a rule, not a ranking. More than 10 candidates are refused
because the models were trained on at most 10; split such a node into stages.

## Result

```json
{
  "decision": "route",
  "selected_condition": "cancel_order",
  "condition_scores": {"cancel_order": 4.67032, "track_order": -6.233826, "return_order": -4.341026},
  "ranking": ["cancel_order", "return_order", "track_order"],
  "top_score": 4.67032,
  "threshold": -0.648081,
  "model_version": "engine-v1@960e5dd44c60"
}
```

* `decision` is `route` when the best score reaches the threshold, otherwise `no_match` (and `selected_condition` is `null`). `ambiguous` is not produced yet.
* Scores are relevance scores on the scale of the threshold, **not probabilities**. The threshold was tuned on the benchmark validation split.
* `model_version` is the bundle name plus a digest of its files, so a decision can be traced to the exact models.

## Errors

| Exception | When |
|---|---|
| `InvalidRequestError` (a `ValueError`) | the request cannot be scored; the message lists every problem found |
| `BundleError` | a bundle is missing, has an unsupported format, was edited after it was built, or cannot be saved |

Both derive from `PathwiserError`. Nothing is guessed: a role that is not `user` or `assistant`, a duplicate condition id or two identical
descriptions are errors, not silently repaired.

## Bundles

`pathwiser engine build` fits the scorers of a system on the training split, fits fusion and threshold on validation (never on test or an
external set) and writes a directory:

```
bundle.json              format, system, threshold, preprocessing options, checksum of every file
scorers/<name>/...       one folder per scorer
decision/fusion.joblib   the score fusion
```

By default the system is the one `pathwiser report dev` selected; pass `--system "st_lgbm|tau"` for another one. Only the plain threshold rule is
supported in bundles for now.

* **Integrity.** Every file is checksummed; `Engine.load` refuses a bundle whose files differ (`verify=False` skips the check).
* **Trust.** Tree and regression models are stored with `joblib`, which is pickle. Load only bundles you or someone you trust built.
* **Encoders.** The frozen sentence encoders are not in the bundle; `sentence-transformers` fetches them by name on first use (offline: have
  them in the Hugging Face cache). The engine writes no embedding cache to disk.
* **Same text policy as training.** Requests pass through the same normalisation, context bounding and query rendering as the training records
  (`Preprocessor.input_block`).

## Behaviour you can rely on

* Equal requests and equal bundles give equal results; `route_many` gives the same decisions as `route` one by one.
* On 500 random validation examples the engine's decisions equal the decisions computed from the stored scores of the same models (0 differences);
  the scores themselves differ by up to 0.1, which is encoder batching and float16 rounding.
* Latency on a laptop CPU (16 GB RAM) with the selected bundle: about 160 ms per single request once the models are loaded, and about 20 s for
  the first call, which loads two encoders. Throughput under load was not measured.
