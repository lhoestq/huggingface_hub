"""Filter ultrachat_200k on a Spark cluster: keep long multi-turn conversations.

Run with `spark-submit` (see the CLI command in this folder's README). The dataset is
mounted read-only at /mnt/data on the driver *and* on the Spark workers.
"""

import os

from pyspark.sql import SparkSession

DATA_DIR = os.environ.get("DATA_DIR", "/mnt/data")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/ultrachat-filtered")

spark = (
    SparkSession.builder.appName("filter-ultrachat")
    # Storage buckets are mounted through FUSE, where Hadoop's default output committer
    # misbehaves (it leaves the data in '_temporary'). These settings commit files in place
    # and skip the checksum files, so 'df.write.parquet()' works on a mounted bucket.
    .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
    .config("spark.hadoop.mapreduce.fileoutputcommitter.skip.commit.manifest.file", "true")
    .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
    .config("spark.hadoop.fs.file.impl.disable.cache", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")  # keep the Job logs readable

df = spark.read.parquet(f"{DATA_DIR}/data/train_sft-*.parquet")
enriched = df.selectExpr(
    "prompt_id",
    "prompt",
    "messages",
    "size(messages) as n_messages",
    "aggregate(transform(messages, m -> length(m.content)), 0, (acc, x) -> acc + x) as total_chars",
).cache()

total = enriched.count()
kept = enriched.where("n_messages >= 6 AND total_chars BETWEEN 1000 AND 12000")
kept.write.mode("overwrite").parquet(OUTPUT_DIR)

print(f"{total:,} conversations read, kept {kept.count():,} in {OUTPUT_DIR}")
spark.stop()
