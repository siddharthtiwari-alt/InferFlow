# Reproducing InferFlow experiments

Use Python 3.13 and the dependencies in requirements.txt. Run commands from the repository root. The offline suite needs no model. The native measurements require the runtime described in the [README](../README.md).

## Inspect the saved run

Open index.html locally. The nine linked reports contain their own recorded data. Run these commands to test the checkout and regenerate the overview.

    python verify_suite.py
    python build_studio.py
    git diff --exit-code -- index.html

The verification script expects 66 passing tests. Update this count when adding tests. For live monitoring start the local server with the following command and open http://127.0.0.1:8100/ in a browser.

    python -m uvicorn studio:app --host 127.0.0.1 --port 8100

## Repeat the native experiments

Use a separate working copy. These commands replace recordings. Keep the original measurements in Git as a reference. Close other inference processes before measuring. The runtime needs native completion streaming, token counts, metrics, prompt caching and n-gram speculation.

    python baseline.py --benchmark
    python load_test.py
    python policy_benchmark.py --measure
    python batch_benchmark.py --measure
    python prefix_benchmark.py
    python prefix_lab.py
    python spec_benchmark.py
    python spec_report.py
    python routing.py
    python controls.py
    python monitor.py

The controls replay the request placement saved by routing.py. Keep those two recordings together. The workload uses local public examples. Review prompts, generated answers and metadata before sharing any new recording.

## Rebuild the educational experiments

    python paging_demo.py
    python scheduler_demo.py
    python build_studio.py

The paging demo uses the recorded prefix lengths. The scheduler simulator uses recorded batching lengths and a deterministic cost model. The included evidence checks assume the original workload shape and model behavior. A different model or workload can change output lengths, matches and test results.

See the [engineering review](REVIEW.md) for the interpretation of each metric and the matched controls.
