---
license: apache-2.0
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-classification
language:
- en
tags:
- agents
- multi-agent
- routing
- orchestration
- lora
- qwen3
---

# Totem Router 8B

A LoRA adapter for [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) that picks the right AI agent for a task, or says
that none fits, in one forward pass.

Give it a task and a list of agents (what each can do, and what data it can access). It returns one agent from the list, or
"none fits" so the task can go to a person. It never generates text, so it can't name an agent that isn't listed, and the
order of the list doesn't change the answer.

The release pairs a rank-32 adapter with Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`. The SHA-256 of `adapter_model.safetensors` is `d1d89b917de9099af00fbd891b2775bb76e9606a4bc000ca32bffc4fc7d2dfae`.

Code, HTTP server, evaluation and training script: [github.com/brandontautuan/totem-router](https://github.com/brandontautuan/totem-router).

## How to use

The adapter expects an exact prompt format and reads scores for specific tokens, so use the `totem_router` package:

```sh
pip install git+https://github.com/brandontautuan/totem-router
```

```python
from totem_router import Router

router = Router()  # Qwen/Qwen3-8B + totemlayer/totem-router-8b
agents = [
    {"id": "billing", "name": "Billing Support", "capabilities": ["issue refunds"], "sharedContext": "Invoices 2024-2025"},
    {"id": "identity", "name": "Identity Support", "capabilities": ["reset passwords", "unlock accounts"]},
]
print(router.route("specialist", "I was charged twice for invoice INV-20931.", agents).agent_id)  # an id, or None
```

`kind` is `"orchestrator"` (someone to plan and coordinate) or `"specialist"` (someone to do the work). Each candidate is
`{"id", "name", "capabilities": [...], "sharedContext"?}`; `sharedContext` describes the records, systems or regions the
agent can access.

## Results

233 held-out requests across 20 company scenarios, each scored in two opposite roster orders. The 466 decisions are compared with the included answer key.

| Model | Correct | Wrong agent picked | Said "none fits" when one did | Answer changed when reordered |
|---|---:|---:|---:|---:|
| **Totem Router 8B** | **464/466** | **0** | 2 | **0** |
| Claude Opus 5.5 | 464/466 | 1 | 1 | 3 |
| Claude Sonnet 5.5 | 463/466 | 3 | 0 | 4 |
| Claude Haiku 5.5 | 427/466 | 37 | 2 | 17 |

Median latency on one A10G in bf16: 90 ms with 5 agents, 149 ms with 12, 285 ms with 32, 469 ms with 64.

## Training

The training run used 11,897 routing requests. LoRA rank 32 (alpha 64, dropout 0.05) on all attention and
MLP projections, learning rate 1.5e-4, 2 epochs; about 33 minutes on one RTX PRO 6000. The loss maximizes the total
probability of every acceptable answer.

## Limitations

- Scores describe performance on the included English workplace benchmark. Rosters above 36 agents were measured for speed only.
- One agent per call; it doesn't plan or do the work.
- Resistance to instructions hidden in task text was trained in but not adversarially tested.

## License

Apache 2.0. The base model, Qwen3-8B, is Apache 2.0 (Alibaba Cloud / Qwen team); see NOTICE.
