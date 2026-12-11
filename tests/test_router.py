import json
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient
from pydantic import ValidationError

from totem_router.routing import Assignment, Candidate, Decision, InvalidDecision, parse_decision
from totem_router.server import create_app


def candidate(agent_id, runtime=None):
    result = {"id": agent_id, "name": agent_id, "capabilities": ["translation"]}
    if runtime is not None:
        result["runtime"] = runtime
    return result


def assignment(*candidates):
    return {"kind": "specialist", "task": "Translate this paragraph.", "candidates": candidates}


def envelope(request):
    return {
        "model": "totem-router",
        "stream": False,
        "temperature": 0,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "Route the request."},
            {"role": "user", "content": json.dumps(request)},
        ],
    }


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.client = TestClient(create_app(self.backend))
        self.payload = envelope(assignment(candidate("fr")))
        self.url = "/v1/chat/completions"

    def test_worker_contract(self):
        for agent_id in ("fr", None):
            with self.subTest(agent_id=agent_id):
                decision = Decision(agentId=agent_id, reason="Reviewed the roster.")
                self.backend.decide.return_value = decision
                response = self.client.post(self.url, json=self.payload)
                self.assertEqual(response.status_code, 200)
                choice, = response.json()["choices"]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["role"], "assistant")
                self.assertEqual(json.loads(choice["message"]["content"]), decision.model_dump())
                self.assertEqual(self.backend.decide.call_args.args[1], 256)

    def test_roster(self):
        ready = candidate("ready", {"availability": "ready", "provider": "local"})
        offline = candidate("offline", {"availability": "unavailable"})
        legacy = candidate("legacy")
        for roster, expected in [
            ([offline, ready, legacy], ["ready"]), ([offline, legacy], ["legacy"]), ([offline], []),
        ]:
            data = Assignment.model_validate_json(json.dumps(assignment(*roster)))
            self.assertEqual([c.id for c in data.eligible()], expected)
        with self.assertRaises(ValidationError):
            Assignment.model_validate_json(json.dumps(assignment(ready, ready)))

    def test_invalid_requests_do_not_run_inference(self):
        invalid = [
            ({"model": "other"}, 404), ({"messages": []}, 422), ({"stream": True}, 422),
            ({"messages": [{"role": "user", "content": "{}"}]}, 422),
        ]
        for changes, status in invalid:
            with self.subTest(changes=changes):
                self.assertEqual(self.client.post(self.url, json=self.payload | changes).status_code, status)
        self.assertEqual(self.client.post(self.url, content=b"x"*262145).status_code, 413)
        self.backend.decide.assert_not_called()

    def test_auth_and_invalid_completion(self):
        self.backend.decide.side_effect = InvalidDecision("Invalid selection.")
        client = TestClient(create_app(self.backend, api_key="unit-test"))
        self.assertEqual(client.post(self.url, json=self.payload).status_code, 401)
        self.backend.decide.assert_not_called()
        response = client.post(self.url, json=self.payload, headers={"Authorization": "Bearer unit-test"})
        self.assertEqual(response.status_code, 502)

    def test_model_output_must_name_an_eligible_agent_or_abstain(self):
        roster = [Candidate(**candidate("fr"))]
        for agent_id in ("fr", None):
            output = json.dumps({"agentId": agent_id, "reason": "Reviewed the task."})
            self.assertEqual(parse_decision(output, roster).agentId, agent_id)
            self.assertEqual(parse_decision(f"```json\n{output}\n```", roster).agentId, agent_id)
        for output in ("incomplete", '{"agentId":"elsewhere","reason":"picked"}', '{"agentId":null}'):
            with self.assertRaises(InvalidDecision):
                parse_decision(output, roster)
