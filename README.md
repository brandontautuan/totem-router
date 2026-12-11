# Totem Router

Run a local HTTP service that selects an agent for a task. Give it the role you need, a task description, and a roster. It returns an eligible agent ID and a reason, or `null` when nobody fits.

Try routing a task in your browser. [Totem Router on Hugging Face](https://huggingface.co/spaces/totemlayer/totem-router)

## Install and run

Use Python 3.10 or newer. Install directly from GitHub:

```sh
pip install "git+https://github.com/brandontautuan/totem-router.git"
totem-router
```

The first start downloads [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), an upstream instruction model. Inference runs locally. The default model ranks the eligible roster alongside an explicit no-match option. The service automatically selects CUDA, Apple Silicon MPS, or CPU and listens on `127.0.0.1:8000`. On an NVIDIA host, install a matching CUDA-enabled PyTorch build if your environment ships CPU-only PyTorch. Use `totem-router --device cuda` to require the GPU.

## Send a task

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "totem-router",
    "messages": [{
      "role": "user",
      "content": "{\"kind\":\"specialist\",\"task\":\"Translate the paragraph into French.\",\"candidates\":[{\"id\":\"fr\",\"name\":\"French translator\",\"capabilities\":[\"French translation\"]},{\"id\":\"db\",\"name\":\"Database engineer\",\"capabilities\":[\"SQL tuning\"]}]}"
    }]
  }'
```

Read the JSON string in `choices[0].message.content`. A successful decision has this shape:

```json
{"agentId":"fr","reason":"The agent can translate the paragraph into French."}
```

Set `kind` to `orchestrator` for coordination or `specialist` for execution. Each candidate has a unique `id`, `name`, and list of `capabilities`. Optionally provide `sharedContext` and a `runtime`. A ready runtime has `{"availability":"ready","provider":"local"}` and an optional `model`. Ready agents take priority. With no ready agents, candidates with no runtime record are eligible. Candidates marked `{"availability":"unavailable"}` are excluded. The caller supplies its authorized roster and retains responsibility for assigning work.

## Use your own weights

```sh
totem-router --model /path/to/chat-checkpoint --device cuda
```

Use a Transformers causal language model with safetensors weights and a tokenizer chat template. A Hugging Face model ID also works. For a separately distributed LoRA adapter, install the extra and specify its matching base:

```sh
pip install "totem-router[lora] @ git+https://github.com/brandontautuan/totem-router.git"
totem-router --model /path/to/base --adapter /path/to/adapter --device cuda
```

This repository contains the inference service. The original Totem fine-tune and its evaluation set are separate artifacts. An accuracy result depends on the checkpoint and evaluation set used.

## Connect the Totem Slack worker

Set `TOTEM_SLACK_QWEN_BASE_URL` on the worker to `http://127.0.0.1:8000/v1` for a colocated service, or to the router's HTTPS base URL across hosts. Set `TOTEM_SLACK_QWEN_MODEL=totem-router` to match the served name. To enable bearer authentication, set the same `TOTEM_SLACK_QWEN_API_KEY` in the service and worker environments. For remote access, put TLS and the worker's network access rule in front of the service.

`GET /health` returns 200 once the model has loaded. The completion endpoint accepts one user message containing the assignment, optionally preceded by a system message for compatibility with the Slack worker. The service uses its own routing instructions. A valid abstention returns HTTP 200 with a null ID. Invalid model output or an unknown candidate ID returns HTTP 502.

## Development

```sh
pip install -e ".[test]"
python -m unittest discover -s tests
```

The source is distributed under the [MIT License](LICENSE). Each model retains its own license.
