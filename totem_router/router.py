"""In-process API: load the base model and the Totem Router adapter once, then route tasks to agents."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .encoding import MAX_CANDIDATES, Encoder, decide, forward, shared_context

DEFAULT_BASE = "Qwen/Qwen3-8B"
DEFAULT_ADAPTER = "totemlayer/totem-router-8b"
# The Hub revisions the release was evaluated with. Downloads of the default repos are pinned to them, so an upstream
# change to Qwen3-8B (weights, tokenizer or chat template) or to the adapter repo cannot silently change decisions.
DEFAULT_BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DEFAULT_ADAPTER_REVISION = "098655b3d133b9603917c77ad1abed374e627277"
KINDS = ("orchestrator", "specialist")


@dataclass
class Decision:
    """The router's choice. `agent_id` is None when the router abstains because no candidate fits."""

    agent_id: str | None
    scores: dict[str, float]  # raw logit per candidate id, plus "?" for abstain

    @property
    def abstained(self) -> bool:
        return self.agent_id is None


def validate(request: Mapping[str, Any]) -> None:
    """Raise ValueError unless the request has the shape the model was trained on."""
    if not isinstance(request, Mapping):
        raise ValueError("request must be a JSON object")
    if request.get("kind") not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if not isinstance(request.get("task"), str) or not request["task"].strip():
        raise ValueError("task must be a non-empty string")
    cands = request.get("candidates")
    if not isinstance(cands, list) or not 1 <= len(cands) <= MAX_CANDIDATES:
        raise ValueError(f"candidates must be a list of 1 to {MAX_CANDIDATES} agents")
    if any(not isinstance(c, Mapping) for c in cands):
        raise ValueError("every candidate must be a JSON object")
    ids = [c.get("id") for c in cands]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("every candidate needs a unique string id")
    for c in cands:
        if not isinstance(c.get("name"), str):
            raise ValueError("every candidate needs a string name")
        caps = c.get("capabilities")
        if not isinstance(caps, list) or not all(isinstance(x, str) for x in caps):
            raise ValueError("capabilities must be a list of strings")
        shared_context(c)


def resolve_revision(repo: str, revision: str | None = None) -> str | None:
    """The Hub revision to load `repo` at: `revision` if given, the pinned release revision for the default base and
    adapter repos, else None (the repo's default branch; ignored for local directories)."""
    if revision:
        return revision
    return {DEFAULT_BASE: DEFAULT_BASE_REVISION, DEFAULT_ADAPTER: DEFAULT_ADAPTER_REVISION}.get(repo)


def _abstain_margin(adapter: str, revision: str | None = None) -> float:
    path = os.path.join(adapter, "routing.json")
    if not os.path.isdir(adapter):
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(adapter, "routing.json", revision=revision)
        except Exception:  # noqa: BLE001 - the margin is optional; 0.0 is the released default
            return 0.0
    try:
        with open(path) as f:
            return float(json.load(f).get("abstain_margin", 0.0))
    except (OSError, ValueError):
        return 0.0


class Router:
    """Loads Qwen3-8B plus the LoRA adapter (merged once at load) and routes tasks.

    adapter: Hugging Face repo id or local directory holding adapter_config.json / adapter_model.safetensors
             (default: $TOTEM_ROUTER_ADAPTER, else totemlayer/totem-router-8b).
    base:    base model repo id or directory, the Qwen3-8B the adapter was trained on
             (default: $TOTEM_ROUTER_BASE, else Qwen/Qwen3-8B).
    adapter_revision / base_revision: Hub revision (commit, branch or tag) to load each repo at
             (default: $TOTEM_ROUTER_ADAPTER_REVISION / $TOTEM_ROUTER_BASE_REVISION; the default repos are pinned to the
             released revisions, other repo ids load their default branch).
    """

    def __init__(self, adapter: str | None = None, base: str | None = None, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, margin: float | None = None,
                 adapter_revision: str | None = None, base_revision: str | None = None):
        from peft import PeftModel

        adapter = adapter or os.environ.get("TOTEM_ROUTER_ADAPTER", DEFAULT_ADAPTER)
        base = base or os.environ.get("TOTEM_ROUTER_BASE", DEFAULT_BASE)
        adapter_revision = resolve_revision(adapter, adapter_revision or os.environ.get("TOTEM_ROUTER_ADAPTER_REVISION"))
        base_revision = resolve_revision(base, base_revision or os.environ.get("TOTEM_ROUTER_BASE_REVISION"))
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=base_revision)
        self.encoder = Encoder(self.tokenizer)
        model = AutoModelForCausalLM.from_pretrained(base, revision=base_revision, dtype=dtype, device_map={"": device},
                                                     attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision).merge_and_unload().eval()
        self.margin = _abstain_margin(adapter, adapter_revision) if margin is None else margin

    def route(self, kind: str, task: str, candidates: Sequence[Mapping[str, Any]]) -> Decision:
        """Pick one candidate for `kind` ("orchestrator" or "specialist"), or abstain."""
        return self.route_many([{"kind": kind, "task": task, "candidates": list(candidates)}])[0]

    @torch.inference_mode()
    def route_many(self, requests: Sequence[Mapping[str, Any]], batch_size: int = 8) -> list[Decision]:
        """Route several requests; each is {"kind", "task", "candidates"}. Batched forward passes, same decisions."""
        for r in requests:
            validate(r)
        out: list[Decision] = []
        for i in range(0, len(requests), batch_size):
            chunk = requests[i:i + batch_size]
            encoded = [self.encoder.encode(r) for r in chunk]
            scores = forward(self.model, [(e[0], e[1]) for e in encoded], device=self.device)
            for r, e, s in zip(chunk, encoded, scores):
                s = s.tolist()
                ids = [r["candidates"][j]["id"] for j in e[3]]  # candidate ids in the encoded (canonical) order
                pick = decide(s, self.margin)
                out.append(Decision(agent_id=ids[pick - 1] if pick else None,
                                    scores={"?": s[0], **{cid: s[1 + p] for p, cid in enumerate(ids)}}))
        return out
