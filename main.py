import os
from pathlib import Path

import findspark
findspark.init()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def to_file_uri(p: Path) -> str:
    return "file:///" + str(p.resolve()).replace("\\", "/")


if __name__ == "__main__":
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("PySparkAssignment1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.python.worker.reuse", "false")
        .getOrCreate()
    )

    project_dir = Path(__file__).parent
    data_glob = project_dir / "data" / "*.txt"
    input_path = to_file_uri(data_glob)

    raw = spark.sparkContext.wholeTextFiles(input_path)

    books_df = (
        raw.toDF(["path", "text"])
        .withColumn("file_name", F.regexp_extract("path", r"([^/\\\\]+)$", 1))
        .select("file_name", "text")
    )

    title_re = r"(?mi)^Title:\s*(.+?)\s*$"
    lang_re = r"(?mi)^Language:\s*(.+?)\s*$"
    enc_re  = r"(?mi)^Character set encoding:\s*(.+?)\s*$"

    release_year_re = r"(?mi)^Release Date:\s*.*?(\b(18|19|20)\d{2}\b)"

    meta = (
        books_df
        .withColumn("title_raw", F.regexp_extract("text", title_re, 1))
        .withColumn("language_raw", F.regexp_extract("text", lang_re, 1))
        .withColumn("encoding_raw", F.regexp_extract("text", enc_re, 1))
        .withColumn("release_year_str", F.regexp_extract("text", release_year_re, 1))
    )

    meta = (
        meta
        .withColumn("title", F.nullif(F.trim(F.col("title_raw")), F.lit("")))
        .withColumn("language", F.nullif(F.trim(F.col("language_raw")), F.lit("")))
        .withColumn("encoding", F.nullif(F.trim(F.col("encoding_raw")), F.lit("")))
        .drop("title_raw", "language_raw", "encoding_raw")
    )

    meta2 = meta.withColumn("release_year", F.expr("try_cast(release_year_str as int)")).drop("release_year_str")

    meta2 = meta2.filter((F.col("release_year").isNotNull()) & (F.col("release_year") >= 1500) & (F.col("release_year") <= 2026))

    books_per_year = meta2.groupBy("release_year").count().orderBy("release_year")

    common_lang = (
        meta2.filter(F.col("language").isNotNull())
        .groupBy("language")
        .count()
        .orderBy(F.desc("count"), F.asc("language"))
    )

    avg_title_len = (
        meta2.filter(F.col("title").isNotNull())
        .select(F.avg(F.length("title")).alias("avg_title_length"))
    )

    print("\n=== Books per year ===")
    books_per_year.show(50, truncate=False)

    print("\n=== Most common languages ===")
    common_lang.show(50, truncate=False)

    print("\n=== Average title length ===")
    avg_title_len.show(truncate=False)

    total_files = books_df.count()
    total_meta = meta.count()
    total_meta2 = meta2.count()

    print("\n=== Diagnostics ===")
    print(f"Total files read: {total_files}")
    print(f"Rows in meta (before year filter): {total_meta}")
    print(f"Rows in meta2 (after year filter): {total_meta2}")

    missing_year = meta.filter(F.regexp_extract("text", release_year_re, 1) == "")
    missing_cnt = missing_year.count()
    print(f"Rows missing release year: {missing_cnt}")

    if missing_cnt > 0:
        print("\nSample rows missing release year (file_name + first 300 chars):")
        missing_year.select("file_name", F.substring("text", 1, 300).alias("text_head")).show(5, truncate=False)

    spark.stop()
