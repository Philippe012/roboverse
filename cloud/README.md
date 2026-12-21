# Cloud serving comparison

Serves NVIDIA Nemotron 3 Nano 4B with vLLM and with TensorRT-LLM on a rented GPU, then runs the
same load test used for llama.cpp on the laptop (`serving/loadtest.py`), so the results files
compare directly.

Status: cloud, not yet run.

## Run

On a machine with an NVIDIA GPU of 16 GB or more, Docker and the NVIDIA Container Toolkit:

```bash
git clone https://github.com/Philippe012/roboverse.git && cd roboverse
python3 -m venv .venv && . .venv/bin/activate && pip install -r serving/requirements.txt
cloud/compare.sh
```

`compare.sh` starts each server in a container, waits until it answers, runs the load test at
concurrency 1, 2, 4 and 8, and writes `results/<date>-load-vllm.json` and
`results/<date>-load-tensorrt-llm.json`. Set `HF_TOKEN` if the model download needs it.

## Notes

- Both servers load the BF16 checkpoint `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`; the laptop runs
  the Q4_K_M GGUF, so absolute numbers differ by precision as well as by engine and GPU.
- Images are pinned to vLLM v0.35.0 and TensorRT-LLM 1.3.0 (the latest releases on 2026-12-21).
