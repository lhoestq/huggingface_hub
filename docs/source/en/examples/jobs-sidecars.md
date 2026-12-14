<!--⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.
-->
# Job sidecar examples

A sidecar is a Job another Job declares and owns: pass `--sidecars hf-jobs.yaml` to [`hf jobs run`] or [`hf jobs uv run`] and the CLI starts your cluster or server first, waits for it to pass its healthcheck, runs your Job in the same private network group (every member is reachable by bare hostname), then cancels the sidecars. You get multi-machine workloads from one command, with no orchestration code and no leftover Jobs to clean up.

Each example below is a self-contained folder in
[`examples/jobs-sidecars`](https://github.com/huggingface/huggingface_hub/tree/main/docs/source/en/examples/jobs-sidecars) with a `hf-jobs.yaml` (the sidecars) and the script the main Job runs.

> [!TIP]
> Sidecars are experimental: [`run_job`]`(..., sidecars=...)` and `--sidecars` may change without notice. Set `HF_HUB_DISABLE_EXPERIMENTAL_WARNING=1` to silence the warning. See [Run and manage Jobs](../guides/jobs) for the single-Job CLI.

## Count a big dataset with Dask

`open-web-math/open-web-math` is 6.3M rows spread over 114 parquet files, and a row count only needs the footers, so the main Job (a `cpu-basic` Dask client) maps one footer read per file onto three `cpu-upgrade` workers with the dataset mounted read-only on them. Wall time is a minute, of which the Dask computation is 3 to 4 seconds: everything else is cluster boot, which the orchestrator waits on for you. Reaching for the files over
`hf://datasets/...` URIs instead of mounting them works too and drops the volume entirely, but costs a couple of extra seconds here.

```bash
cd docs/source/en/examples/jobs-sidecars/dask-count
hf jobs uv run --sidecars hf-jobs.yaml -v hf://datasets/open-web-math/open-web-math:/mnt/data count_rows.py

# 114 parquet files mounted in /mnt/data
# 3 workers
# 6,315,233 rows across 114 files in 3.6s
```

## Filter a medium dataset with Spark

`HuggingFaceH4/ultrachat_200k` (207,865 conversations, 730 MB) is filtered with Spark SQL expressions on a standalone cluster made of one `spark-master` sidecar and three `spark-worker` sidecars, while the main Job only submits the app with `spark-submit`. The dataset volume is mounted on the workers, where the files are actually read, and the local folder is mounted at `/app` to ship `filter.py` into the Spark image. The run takes 2 to 3 minutes (most of it cluster boot and the first scan), and to keep the filtered data you mount a storage bucket on the workers *and* on the main Job and pass `--env OUTPUT_DIR=/mnt/out/<name>` — `filter.py` sets the Hadoop committer options Spark needs to write on that mount.

```bash
cd docs/source/en/examples/jobs-sidecars/spark-filter
hf jobs run --sidecars hf-jobs.yaml --flavor cpu-upgrade \
  -v hf://datasets/HuggingFaceH4/ultrachat_200k:/mnt/data -v .:/app \
  apache/spark:4.0.5-python3 /opt/spark/bin/spark-submit --master spark://spark-master:7077 /app/filter.py

# 207,865 conversations read, kept 133,998 in /tmp/ultrachat-filtered
```

## Rephrase a small dataset with pandas and vLLM on a GPU

A `vllm` sidecar serves `Qwen/Qwen4-35B-A3B-FP8` from a read-only model mount on a single H200, and the main Job — a CPU UV script — reads 32 GSM8K questions with pandas, sends them to `http://vllm:8000/v1` 16 at a time and writes a new parquet file (mount a storage bucket if you want to keep it). The healthcheck on `http://vllm:8000/health` is all that gates the run, and the GPU is released the second the script exits. Expect around 6 minutes of cold start (56 GB of weights plus kernel compilation) for 2.5 seconds of rephrasing, so the bill is almost entirely boot time: reuse one server across many rows instead of starting one per row, and leave CUDA graphs on — dropping `--enforce-eager` and `--gdn-prefill-backend triton` took this run from 22.5 s to 2.5 s.

```bash
cd docs/source/en/examples/jobs-sidecars/vllm-rephrase
hf jobs uv run --sidecars hf-jobs.yaml --flavor cpu-basic -v hf://datasets/openai/gsm8k:/mnt/data rephrase.py

# Read 32 rows from /mnt/data/main/test-00000-of-00001.parquet
# Rephrased 32 rows in 2.5s -> /tmp/gsm8k-rephrased.parquet
```
