"""Route one support request to the right agent. Needs a CUDA GPU with ~17 GB free (Qwen3-8B in bf16)."""
from totem_router import Router

router = Router()  # downloads Qwen/Qwen3-8B and the totemlayer/totem-router-8b adapter on first use

agents = [
    {"id": "billing", "name": "Billing Support", "capabilities": ["issue refunds", "investigate duplicate charges"],
     "sharedContext": "Stripe invoices and payments, 2024-2025"},
    {"id": "api-us", "name": "API Support (US)", "capabilities": ["troubleshoot API errors", "read gateway logs"],
     "sharedContext": "US-East API gateway logs"},
    {"id": "api-eu", "name": "API Support (EU)", "capabilities": ["troubleshoot API errors", "read gateway logs"],
     "sharedContext": "EU-West API gateway logs"},
]

for task in [
    "I was charged twice for invoice INV-20931 in March. Can I get a refund?",
    "POST /v2/orders has returned 502 for our Frankfurt customers since 09:00 CET.",
    "Can someone translate our refund policy into Japanese?",
]:
    d = router.route("specialist", task, agents)
    print(f"{task[:60]:60} -> {d.agent_id or 'abstain (no agent fits)'}")
