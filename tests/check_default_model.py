"""Exercise the public default checkpoint using task and roster data only."""
from totem_router.routing import Assignment, DEFAULT_MODEL, LocalModel

roster = [
    {"id": "fr", "name": "French translator", "capabilities": ["French translation"]},
    {"id": "db", "name": "Database engineer", "capabilities": ["SQL tuning"]},
]
cases = [
    ("Translate this paragraph into French.", "fr"),
    ("Profile a slow PostgreSQL query and tune its SQL indexes.", "db"),
    ("Repair the leaking copper pipe under my kitchen sink.", None),
]
router = LocalModel(DEFAULT_MODEL, "cpu")
errors = []
for task, expected in cases:
    request = Assignment(kind="specialist", task=task, candidates=roster)
    result = router.decide(request, 120)
    print(task, result.model_dump_json(), flush=True)
    if result.agentId != expected:
        errors.append((task, expected, result.agentId))
assert not errors, errors
