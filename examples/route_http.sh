#!/usr/bin/env bash
# Start the server first:  python serve/serve_router.py Qwen/Qwen3-8B totemlayer/totem-router-8b --port 8162
set -euo pipefail
URL=${URL:-http://127.0.0.1:8162}

# Plain endpoint: send the routing request itself.
curl -s "$URL/v1/route" -H 'Content-Type: application/json' -d '{
  "kind": "specialist",
  "task": "Find all open Jira tickets assigned to me that mention SSO.",
  "candidates": [
    {"id": "jira",   "name": "Jira MCP server",   "capabilities": ["search issues", "update tickets"], "sharedContext": "Jira Cloud: ACME project"},
    {"id": "github", "name": "GitHub MCP server", "capabilities": ["search code", "open pull requests"], "sharedContext": "GitHub org acme"},
    {"id": "drive",  "name": "Drive MCP server",  "capabilities": ["search documents", "read files"], "sharedContext": "Company shared drive"}
  ]
}'
echo

# OpenAI-style endpoint (same decision): the user message holds the request as JSON.
curl -s "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "totem-router-8b",
  "messages": [
    {"role": "system", "content": "route"},
    {"role": "user", "content": "{\"kind\":\"orchestrator\",\"task\":\"Plan our SOC 2 audit prep across engineering, HR and IT, with owners and deadlines.\",\"candidates\":[{\"id\":\"lead\",\"name\":\"Compliance Lead\",\"capabilities\":[\"plan multi-team workstreams\",\"delegate tasks to specialists\",\"track deadlines\"]},{\"id\":\"evidence\",\"name\":\"Evidence Collector\",\"capabilities\":[\"export access logs\",\"screenshot configurations\"],\"sharedContext\":\"AWS org, Okta\"}]}"}
  ]
}'
echo
