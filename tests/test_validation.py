import json
import unittest
from unittest.mock import Mock

from totem_router import validate
from totem_router.encoding import Encoder


class ValidationTests(unittest.TestCase):
    def test_null_context_matches_omission_in_sort_and_prompt(self):
        tok = Mock()
        tok.encode.return_value = [1]
        encoder = Encoder(tok)
        agent = {"id": "a", "name": "Agent", "capabilities": ["search"]}
        other = dict(agent, id="b", sharedContext="EU")
        for candidate in (agent, dict(agent, sharedContext=None), dict(agent, sharedContext="")):
            request = {"kind": "specialist", "task": "Search", "candidates": [other, candidate]}
            validate(request)
            self.assertEqual(encoder.encode(request)[3], [1, 0])
            messages = tok.apply_chat_template.call_args.args[0]
            rows = json.loads(messages[1]["content"])[2]
            self.assertEqual([row[3] for row in rows], ["", "EU"])

    def test_invalid_requests_raise_value_error(self):
        agent = {"id": "a", "name": "Agent", "capabilities": ["search"]}
        request = {"kind": "specialist", "task": "Search", "candidates": [agent]}
        for invalid in ([], dict(request, task="  "), dict(request, candidates=[None]),
                        dict(request, candidates=[dict(agent, id=5)])):
            with self.subTest(request=invalid), self.assertRaises(ValueError):
                validate(invalid)
        for value in ({}, [], False, 0):
            with self.subTest(context=value), self.assertRaises(ValueError):
                validate(dict(request, candidates=[dict(agent, sharedContext=value)]))
