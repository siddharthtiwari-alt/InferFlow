# InferFlow

[![Python checks](https://github.com/siddharthtiwari-alt/InferFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/siddharthtiwari-alt/InferFlow/actions/workflows/ci.yml)

**A CPU inference lab for Qwen3.** Explore how scheduling, caching and speculative decoding affect response time, throughput and memory. The project combines real llama.cpp runs with a Python reference implementation of paged attention and a token-level scheduler simulation.

![InferFlow Studio comparing ordinary and speculative generation](docs/studio.png)

## Try it in a minute

Download or clone the repository, then open [index.html](index.html) locally. The nine recorded labs work offline without Python, model weights or API keys. Select **Speculation** and compare the first two pairs of bars. Repetition benefits from drafting while changing numbers can invalidate a guessed continuation.

On Windows, [InferFlow.cmd](InferFlow.cmd) offers offline viewing, the live monitor, report generation and tests. For Python setup on Windows and Linux see below.

## Results worth investigating

| Question | Recorded result | Evidence |
|---|---|---|
| Does dynamic batching improve throughput? | Four dynamic slots delivered 30.28 output tokens/s versus 19.18 serial on the eight-job workload. | [Batching](data/batch_benchmark-results.json) |
| How much does a warm prefix help? | Median time to first token fell from 1,277 to 69 ms for an exact repeat. Initial seed cost was separate. | [Paired runs](data/prefix_benchmark-results.json) |
| Can speculation backfire? | Draft 8 reduced median total latency from 1,815 to 825 ms for repetition and raised it from 2,015 to 2,256 ms for a changing pattern. | [Speculation](data/spec_benchmark-results.json) |
| Did adaptive routing win? | At four clients, Adaptive reached 46.10 tokens/s and a matched two-process ordinary control reached 45.97. The evidence cannot establish an advantage. | [Controls](data/controls.json) |

These are local observations from a Ryzen 7 5700U, 16 GB RAM, Windows and Qwen3-0.6B Q8_0. The stress suite comprises 96 short requests in eight runs. It checks 72 output pairs using token IDs, text and stop reasons. Each run has only 12 observations, so nearest-rank P95 and P99 both select its maximum. See [engineering review](docs/REVIEW.md) for limitations.

## Run locally

Python 3.13 is the tested version. In a fresh checkout create a virtual environment and activate it using the command for your shell.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS
source .venv/bin/activate
```

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -v
python build_studio.py
python -m uvicorn studio:app --host 127.0.0.1 --port 8100
```

Open [InferFlow Studio](http://127.0.0.1:8100/). The server and tests work with recorded data alone. Ctrl+C stops a foreground server. The GitHub Actions workflow runs offline tests and checks the generated overview on Windows and Linux. Installing dependencies requires network access.

### Optional live inference

Supply your own local llama.cpp server and model. The recorded setup used llama.cpp build 13548 (18e1bd7e5). Match the model digest in [data/baseline.json](data/baseline.json) for reproduction. Put the following files under `runtime/` or set `INFERFLOW_RUNTIME` to the absolute directory with the same layout.

```text
runtime/
  model.gguf                Qwen3-0.6B Q8_0
  bin/
    llama-server.exe        llama-server on Linux
    ...                     matching runtime libraries
```

The server needs streaming completions with token IDs, native timing counters, and `--spec-type ngram-simple` with the lookup and draft length flags used in [engine.py](engine.py). **Live monitor → Start local run** warms two local processes, runs 12 public prompts and releases both processes. Host CPU and RAM telemetry uses Windows counters. Other platforms show missing values. Bind to loopback only. This is a local benchmarking tool.

## Architecture

```mermaid
flowchart LR
    A[Studio] --> B[Recorded labs]
    A --> C[FastAPI monitor]
    C --> D[Bounded client workers]
    D --> E[Adaptive router]
    E --> F[Ordinary Qwen3]
    E --> G[Qwen3 with n-gram drafting]
    G -->|Acceptance feedback| E
    F --> H[Latency and output checks]
    G --> H
    H --> C
    I[Saved JSON runs] --> B
    J[Python KV pool] --> K[Token scheduler simulation]
    K --> I
```

## Implementation map

| Layer | Entry points |
|---|---|
| HTTP streaming, queueing and scheduling | [Engine](engine.py), [worker](queue_server.py), [policies](scheduling.py), [batcher](batching.py) |
| KV reuse and paging | [Prefix comparison](prefix_benchmark.py), [reference pool](paged.py), [scheduler simulation](continuous.py) |
| Speculation and routing | [Sampling verifier](speculative.py), [native benchmark](spec_benchmark.py), [controller](routing.py), [matched controls](controls.py) |
| Monitoring | [Dashboard builder](build_studio.py), [FastAPI server](studio.py), [live telemetry](monitor.py) |

See [reproduction instructions](docs/REPRODUCE.md) and the [engineering review](docs/REVIEW.md). The Python reference implementations use synthetic vectors and simulated timing. Native inference relies on llama.cpp's model kernels. Weights and local logs are excluded.
