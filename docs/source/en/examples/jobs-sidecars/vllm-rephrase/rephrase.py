# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "openai"]
# ///
"""Rephrase GSM8K questions with pandas + a vLLM server serving Qwen4-35B-A3B-FP8.

The dataset is mounted read-only at /mnt/data; the vLLM sidecar answers on
http://vllm:8000/v1 (OpenAI-compatible). Output goes to /tmp/gsm8k-rephrased.parquet.

The 16 in-flight requests are what keep the GPU busy: one request at a time, the server
sits idle between them and the same 32 rows take several times longer.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import OpenAI

INPUT = "/mnt/data/main/test-00000-of-00001.parquet"
OUTPUT = "/tmp/gsm8k-rephrased.parquet"
N_ROWS = 32

client = OpenAI(base_url="http://vllm:8000/v1", api_key="EMPTY")

df = pd.read_parquet(INPUT).head(N_ROWS)
print(f"Read {len(df)} rows from {INPUT}")


def rephrase(row: dict) -> str:
    return (
        client.chat.completions.create(
            model="qwen4",
            messages=[
                {
                    "role": "user",
                    "content": f"Rewrite the following problem in simpler words, same meaning, one paragraph:\n{row['question']}",
                }
            ],
            max_tokens=256,
            temperature=0.7,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "off"}},
        )
        .choices[0]
        .message.content.strip()
    )


start = time.time()
with ThreadPoolExecutor(16) as pool:
    df["rephrased"] = list(pool.map(rephrase, df.to_dict("records")))
elapsed = time.time() - start

df.to_parquet(OUTPUT)
print(f"Rephrased {len(df)} rows in {elapsed:.1f}s -> {OUTPUT}")
print(df[["question", "rephrased"]].iloc[0].to_string())
