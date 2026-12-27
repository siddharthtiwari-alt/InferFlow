# Engineering review

## Scope and evidence

The unit of comparison matters. First-token latency measures startup within a request. End-to-end time includes generating the answer. Aggregate throughput counts useful tokens divided by elapsed wall time. Projected KV capacity estimates storage for tensor slots. Each answers a different question.

| Component | Evidence | Boundary |
|---|---|---|
| Local engine | [Baseline](../data/baseline.json), [requests](../data/queue_server-results.json) | Single machine, warmed local process |
| Scheduling | [Native](../data/policy_benchmark-real.json), [simulation](../data/policy_benchmark-results.json) | The overview uses only measured waiting times |
| Batching | [Eight requests per run](../data/batch_benchmark-results.json) | Two trials per policy, workload-specific |
| Prefix caching | [Four paired trials per case](../data/prefix_benchmark-results.json) | Full KV caching during generation in both conditions |
| Paged attention | [Replay](../data/paging_demo-results.json) | One head, synthetic vectors, projected tensor sizes |
| Preemption | [20 configurations](../data/scheduler_demo-results.json) | Deterministic timing model and generated tokens |
| Speculation | [27 requests](../data/spec_benchmark-results.json) | Three trials per mode and prompt, 48-token cap |
| Routing | [72 requests](../data/routing-results.json), [24 controls](../data/controls.json) | Short, closed-loop load test with a 32-token cap |

## Findings and changes

1. Earlier HTML labs inferred live mode from the protocol. Serving them together could target the wrong backend. The original live features now require their own root path. The studio mounts the live monitor separately and serves only the nine report filenames as files. Tests cover blocked log, source, environment and model paths.
2. The control script could index a failed reference row as if it contained a response. It now excludes failed pairs. The overview independently recomputes output equality and checks control placement before summarizing a run. A placement mismatch requires regenerating controls.
3. Server startup errors now identify the selected log file. Diagnostics stay outside the public package. A local log filename check prevents accidental path traversal in this parameter.
4. Percentile inputs outside (0,1] now raise a clear error. Twelve observations cannot support a production tail-latency claim.
5. The dashboard labels Python simulations and memory projections explicitly. The stress counts exclude exploratory browser verification runs.

## What the control changed

The original ordinary run used two active slots in one process. The adaptive controller could route to two processes with four slots combined. Four clients achieved 40.90 and 46.10 tokens/s respectively. Replaying the adaptive placement with two ordinary processes reached 45.97 tokens/s. That leaves a gap of about 0.28%, smaller than observed run-to-run variation. Process placement explains a plausible alternative to an algorithmic speedup. One run per condition cannot isolate every cause.

## Remaining risks

- The router groups prompts using keywords. Its EWMA score ignores proposal coverage, queue delay and cost per accepted token. Each run resets its scores. The new prompts share categories with the calibration set.
- Live experiments start two CPU processes. Do not run overlapping benchmarks or operate multiple monitor instances during measurement. The app permits one experiment per server process.
- Native execution depends on a compatible model, binary and machine. Tests exercise saved evidence and local logic without downloading a model. The Windows resource chart measures the entire host.
- The simulator uses private KV pages and a simplified cost model. The reference pool is single-threaded. Neither is a production GPU allocator. Strict priority can starve jobs under an endless high-priority stream.
- Saved controls and charts are separate files. Recompute them together after changing a workload. Keep prompt data public and synthetic if exporting recordings.

## Verification and next experiment

Use `python -m unittest discover -v`, `python build_studio.py` and `git diff --exit-code -- index.html` after installing requirements. See [the workflow](../.github/workflows/ci.yml). A configured workflow alone does not establish a successful hosted run.

For stronger evidence, randomize and interleave repeated trials with matched server placement and CPU budgets. Record uncertainty across runs. Add longer sequences, independently selected prompt families, open-loop arrivals, cancellation and many more samples per condition. Minimize time per useful token subject to a first-token latency target.
