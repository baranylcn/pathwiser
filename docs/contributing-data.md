# Contributing evaluation data

The largest gap in the evidence is that every evaluation set beyond the public benchmark was written by a language model and checked by language
models. Scenarios written by people are the most useful thing a contributor can add. English and Turkish are both welcome.

## Rules

- **Write every message and every condition yourself.** Do not generate text with a language model, and do not copy from existing datasets, from this
  repository or from real customer conversations.
- **No personal data and no real company or product names.** Invent names, numbers and places.
- **One business context per scenario**, and not a topic that the benchmark already covers (restaurants, hotels, flights, trains, taxis, movies, music,
  banking and payments, weather, calendar, shipping and order support). Look at `data/curated/realistic_v1` and `data/curated/realistic_v2` for the contexts in use.
- **Licensing.** By opening a pull request you agree that your scenarios are released under this repository's MIT license.
- **Use.** Contributed scenarios are evaluation data. They are not used for training unless the pull request says so and a maintainer agrees.

## What a scenario is

A scenario is a workflow node with 2 to 10 candidate conditions (branches) described in plain language, and 5 to 8 examples. Each example is a message,
optionally preceded by earlier turns, and the condition it should be routed to, or no condition at all.

Save files as `data/curated/community/<your-handle>-<language>/scenarios_01.json` (a list of scenarios), plus a short `README.md` in that folder with
your handle, the language and how you wrote the data.

```json
[
  {
    "id": "pet_boarding_router",
    "domain": "pet_boarding",
    "node": {"name": "boarding_request_router", "description": "Decide what the pet owner wants from the boarding kennel."},
    "conditions": {
      "a": "The owner wants to book a stay for a pet",
      "b": "The owner wants to change the dates of an existing stay",
      "c": "The owner asks what vaccinations are required",
      "d": "The owner wants to cancel a booked stay"
    },
    "examples": [
      {"gold": "a", "ctx": [], "msg": "Our beagle needs somewhere to stay the first week of August."},
      {"gold": "b", "ctx": [["a", "Hello, how can I help?"]], "msg": "We got the flights wrong, can the stay start two days later?"},
      {"gold": null, "nm": "sibling_removed", "intent": "d", "cands": ["a", "b", "c"], "ctx": [], "msg": "Forget the booking for Rex, we are staying home."},
      {"gold": null, "nm": "in_domain_uncovered", "ctx": [], "msg": "Do you also groom dogs before pickup?"},
      {"gold": null, "nm": "oos", "ctx": [], "msg": "What is a good name for a goldfish?"}
    ]
  }
]
```

| Field | Meaning |
|---|---|
| `gold` | the letter of the right condition, or `null` when none fits |
| `ctx` | earlier turns as `["u" or "a", "text"]` (user or assistant), oldest first, may be empty. The message is not part of it |
| `nm` | required when `gold` is `null`: `sibling_removed`, `in_domain_uncovered` or `oos` |
| `cands` | optional list of the conditions shown for this example (default: all) |
| `intent` | `sibling_removed` only: the condition the user really wants, which is left out of `cands` |

The three `no_match` kinds: `sibling_removed` means the real branch is missing but a close one is shown (a model that picks the most similar candidate
would be wrong); `in_domain_uncovered` is a normal request for this business that no condition covers; `oos` is unrelated to the business.

## Writing good scenarios

- Make some conditions close neighbours (change a booking, cancel a booking) so the task is not solved by keywords.
- Do not copy the words of the condition into the message. Real people describe the situation, hint, hesitate, answer with "yes please" or "the second one".
- Include a few examples whose answer depends on the earlier turns, and a few with a negation ("I do not want to cancel, just move it").
- Every message in a scenario must differ in wording and in the situation it describes. A careful reader who sees only the node, the conditions and the
  conversation must be able to pick the same answer you intended. If a second condition is also reasonable, rewrite the example.

## Check and submit

```bash
pathwiser sets validate data/curated/community/<your-handle>-<language>
```

The command reports every structural problem (unknown letters, missing `nm`, duplicate messages, wrong number of candidates) and warns about scenarios
with fewer than 4 examples or without a `no_match` example. Then open a pull request. Maintainers check your data against the existing sets for
duplicates, and a second person labels it without seeing your answers; examples on which the two of you disagree are discussed or dropped.
