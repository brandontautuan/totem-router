---
title: Totem Router
emoji: 🧭
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
license: mit
models:
  - onnx-community/Qwen2.5-0.5B-Instruct
short_description: Choose an eligible agent for a task in your browser.
---

# Totem Router

Enter a task, choose the role you need, and supply a roster of candidates. The router returns an eligible agent ID or abstains. Ready agents take priority over candidates without a runtime record.

The first request with eligible candidates downloads the quantized Qwen2.5-0.5B-Instruct model. Transformers.js runs inference on your device. Task text and rosters stay in your browser. [Browser model](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)

For the Python HTTP API, install the package on your own GPU. [Installation and API examples](https://github.com/brandontautuan/totem-router)
