# Totem Router 8B

Pick the right AI agent for a task, or say that none fits, in one forward pass of a fine-tuned Qwen3-8B.

You give it a task and the agents you have (what each can do, and what data it can access). It returns one agent, or
"none fits" so you can hand the task to a person. It never generates text, so it can't name an agent that isn't on your
list or return malformed output, and candidate sorting makes the result independent of roster order.

- **464 of 466 correct** on the included held-out routing benchmark. The two misses were abstentions on the same request in opposite roster orders.
- **90 ms median latency** with five candidates on one 24 GB NVIDIA A10G. The router supports up to 64 candidates.
- **Apache 2.0.** Weights: [totemlayer/totem-router-8b](https://huggingface.co/totemlayer/totem-router-8b), a LoRA
  adapter for [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).

The release pairs the rank-32 adapter with Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`. The adapter weight SHA-256 is `d1d89b917de9099af00fbd891b2775bb76e9606a4bc000ca32bffc4fc7d2dfae`.

## Quickstart

Needs a CUDA GPU with about 17 GB free (Qwen3-8B in bf16) and Python 3.10+.

```sh
pip install git+https://github.com/brandontautuan/totem-router
```

```python
from totem_router import Router

router = Router()  # downloads Qwen/Qwen3-8B and the adapter on first use

agents = [
    {"id": "billing", "name": "Billing Support", "capabilities": ["issue refunds", "investigate duplicate charges"],
     "sharedContext": "Invoices and payments, 2024-2025"},
    {"id": "api-eu", "name": "API Support (EU)", "capabilities": ["troubleshoot API errors", "read gateway logs"],
     "sharedContext": "EU-West API gateway logs"},
    {"id": "identity", "name": "Identity Support", "capabilities": ["reset passwords", "unlock accounts"]},
]

decision = router.route("specialist", "I was charged twice for invoice INV-20931. Can I get a refund?", agents)
print(decision.agent_id)   # an id from your list, or None when no agent fits
print(decision.scores)     # raw score per agent id, plus "?" for "none fits"
```

`router.route_many([...])` batches many requests. To use local copies instead of downloads, pass `Router(adapter=..., base=...)`
or set `TOTEM_ROUTER_ADAPTER` and `TOTEM_ROUTER_BASE`. Downloads of the default repos are pinned to the released revisions
above; pass `base_revision=` / `adapter_revision=` (or set `TOTEM_ROUTER_BASE_REVISION` / `TOTEM_ROUTER_ADAPTER_REVISION`) to
load others.

## What a request looks like

| Field | Meaning |
|---|---|
| `kind` | `"orchestrator"`: someone to plan and coordinate the work, so the agent needs planning, coordination or delegation skills. `"specialist"`: someone to do it, so the agent needs the skill and, when the task depends on a specific record, system or region, access to it in `sharedContext`. |
| `task` | A string with at least one non-whitespace character. The model was trained to ignore routing instructions inside the task. |
| `candidates` | 1 to 64 agents, each `{"id", "name", "capabilities": [...], "sharedContext"?}`. IDs must be unique, non-empty strings. |

The `sharedContext` field is what makes routing access-aware: two agents with the same skills are told apart by the data they
can reach (for example EU logs versus US logs). Supply a string, omit the field, or pass `null` (`None` in Python).
Both APIs treat `null` the same as an omitted field.

## How it works

1. The candidates are sorted into a canonical order (by capabilities, shared context, name, id) and labeled with
   single-token symbols `A`-`Z`, `a`-`z`, `0`-`9`, `+`, `/`. The symbol `?` means "none fits".
2. A fixed instruction plus `[kind, task, rows]` as compact JSON go through Qwen3-8B's chat template.
3. One forward pass. The router reads the next-token scores of `?` and of each candidate's symbol at the last position and
   picks the highest. If `?` scores at least as high as the best agent, it answers "none fits".

Training maximizes the total probability of every acceptable answer (some tasks have more than one right agent), so the model
is never pushed to prefer one of several correct agents. Because there is no generation, a decision costs one prefill.

## Results

**Main test.** 233 held-out requests across 20 company scenarios, each scored with the same roster in two opposite orders. The table reports all 466 decisions against the supplied answer key.

| Model | Correct | Wrong agent picked | Said "none fits" when one did | Answer changed when reordered |
|---|---:|---:|---:|---:|
| **Totem Router 8B** | **464/466 (99.6%)** | **0** | 2 | **0** |
| Claude Opus 5.5 | 464/466 (99.6%) | 1 | 1 | 3 |
| Claude Sonnet 5.5 | 463/466 (99.4%) | 3 | 0 | 4 |
| Claude Haiku 5.5 | 427/466 (91.6%) | 37 | 2 | 17 |

The router's two misses are the same request in both orders, which it declined. On five earlier test sets that were
inspected while the training data was being improved (1,142 decisions), errors were: router 12, Claude Opus 5.5 3,
Claude Sonnet 5.5 15, Claude Haiku 5.5 78. Those sets overstate the router, so the table above is the number to use.

**Speed and cost.** Measured with `serve/serve_router.py` on one NVIDIA A10G (AWS g5.xlarge, $1.006/h on demand), bf16.

| Agents in the request | Median latency |
|---:|---:|
| 5 | 90 ms |
| 12 | 149 ms |
| 32 | 285 ms |
| 64 | 469 ms |

With 24 concurrent callers it served about 9 decisions per second with no errors, which is about $0.03 per 1,000 decisions
at full load. On the main test, the Claude models' median response times over the API were 1,635 ms (Opus 5.5),
986 ms (Sonnet 5.5) and 940 ms (Haiku 5.5), and their cost from measured tokens at list prices was $4.82, $2.38 and
$0.13 per 1,000 decisions.

## Serve it over HTTP

```sh
python serve/serve_router.py Qwen/Qwen3-8B totemlayer/totem-router-8b --port 8162
curl -s localhost:8162/v1/route -d '{"kind":"specialist","task":"Reset my password","candidates":[{"id":"identity","name":"Identity Support","capabilities":["reset passwords"]},{"id":"billing","name":"Billing Support","capabilities":["issue refunds"]}]}'
# {"agentId": "identity", "reason": "...", "abstained": false}
```

- `POST /v1/route` takes the request directly. `POST /v1/chat/completions` accepts the same request as the user message
  of an OpenAI-style call (`"model": "totem-router-8b"`), for clients that already speak that protocol.
- `GET /health` turns 200 only after the model is loaded and warm; `GET /metrics` reports counts, latency and GPU memory.
- Requests are batched. Set `ROUTER_API_KEY_FILE` to require a bearer token, and keep the server on loopback or a private
  network. [examples/route_http.sh](examples/route_http.sh) has both call styles.
- For production, merge the adapter once with `serve/merge_adapter.py` (faster boot, no download at start) and run
  `serve/totem-router.service` under systemd (watchdog, restart on GPU errors, graceful drain). Set `ROUTER_WEIGHTS` to the merged model directory in the service configuration.

## Reproduce the numbers

```sh
python eval/run_eval.py --reference eval/reference_scores.jsonl
```

This routes all 466 decisions in [eval/gate.jsonl](eval/gate.jsonl) and should report 464 correct, 0 wrong, 2 missed and
0 flips, with every decision matching the released reference scores.

### Check the reference scores without a model

```sh
python eval/verify_reference.py        # check the released files
python eval/test_verify_reference.py   # test the checker
```

Both need only Python 3.10+: no GPU, downloads or installed packages. The check passes when the two released files are
byte-identical to the release (SHA-256), every row and forward/reverse pair is complete and valid, and the stored scores give
464 correct, 0 wrong, 2 missed and 0 flips over 466 rows. `--fixture GATE REFERENCE` checks other files in the same format.

This shows that the stored scores support the published counts. It does not run the model, so it cannot show that the weights
produced those scores; `run_eval.py` does run the model, at the [pinned revisions](https://github.com/brandontautuan/totem-router/pull/3)
by default. Candidates are sorted before encoding, so the two rows of a pair give the model the same input: the 466 rows
hold 233 distinct inputs, and 0 flips is the expected result.

## Train your own

```sh
python train/train.py Qwen/Qwen3-8B train.jsonl dev.jsonl out/
```

Each line is a request plus `"ok"`: the list of acceptable agent ids, or `["NONE"]` when no agent fits. The defaults
reproduce the released adapter: LoRA rank 32 (alpha 64, dropout 0.05) on all attention and MLP projections, learning rate
1.5e-4, 2 epochs, 16 examples per step. The best checkpoint on the dev set is kept. It trained in about 33 minutes on one
96 GB RTX PRO 6000.

The training run used 11,897 requests and rosters of 2 to 36 agents. The release includes the held-out benchmark, reference decisions and training script.

## Limitations

- Scores measure agreement with the included answer key on English workplace scenarios. Accuracy for other languages or larger rosters requires separate evaluation.
- It picks one agent per call. It doesn't plan, split tasks or do the work.
- It resolves ambiguous requests (for example relative dates with no reference date) one way or the other; supply the
  context you have.
- Resistance to instructions hidden in task text was trained in but not adversarially tested.
- Uses outside agent routing (ticket triage, tool selection, model choice) fit the request format but are untested.

## License

Apache 2.0, see [LICENSE](LICENSE). The base model, Qwen3-8B, is Apache 2.0 and is downloaded from the Qwen repository;
see [NOTICE](NOTICE).
