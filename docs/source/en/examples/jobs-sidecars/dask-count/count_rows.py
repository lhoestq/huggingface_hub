# /// script
# requires-python = ">=3.12"
# dependencies = ["dask[distributed]", "pyarrow"]
# ///
"""Count the rows of a parquet dataset spread over a Dask cluster.

Only the parquet footers are read, so no row data is downloaded.
The dataset is mounted read-only at /mnt/data (see `hf-jobs.yaml` + `-v`).
"""

import glob
import time

import dask.bag as db
import pyarrow.parquet as pq
from distributed import Client


def count_rows(path: str) -> int:
    return pq.ParquetFile(path).metadata.num_rows  # footer only: no data is downloaded


files = sorted(glob.glob("/mnt/data/**/*.parquet", recursive=True))
print(f"{len(files)} parquet files mounted in /mnt/data")

start = time.time()
with Client("dask-scheduler:8786") as client:
    client.wait_for_workers(3)
    total = db.from_sequence(files, partition_size=4).map(count_rows).sum().compute()
    elapsed = time.time() - start
    print(f"{len(client.scheduler_info()['workers'])} workers")

print(f"{total:,} rows across {len(files):,} files in {elapsed:.1f}s")
