import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

INPUT = "dataset/train/training_features_labeled.parquet"

TRAIN_OUTPUT = "dataset/train/train_features.parquet"
VAL_OUTPUT = "dataset/train/val_features.parquet"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")

print("Connected to DuckDB.")
print("Creating Source1-level train/validation split...")
print()

# Deterministic split:
# 80% Source1 entities -> train
# 20% Source1 entities -> validation
#
# The same Source1 entity can NEVER appear in both sets.

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{INPUT}')
        WHERE MOD(
            ABS(HASH(source1_id)),
            10
        ) < 8
    )
    TO '{TRAIN_OUTPUT}'
    (FORMAT PARQUET);
""")

print("Training split created.")

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{INPUT}')
        WHERE MOD(
            ABS(HASH(source1_id)),
            10
        ) >= 8
    )
    TO '{VAL_OUTPUT}'
    (FORMAT PARQUET);
""")

print("Validation split created.")
print()

# Counts
train_stats = con.execute(f"""
    SELECT
        COUNT(*) AS rows,
        SUM(label) AS positives,
        COUNT(*) - SUM(label) AS negatives,
        COUNT(DISTINCT source1_id) AS source1_entities
    FROM read_parquet('{TRAIN_OUTPUT}')
""").fetchone()

val_stats = con.execute(f"""
    SELECT
        COUNT(*) AS rows,
        SUM(label) AS positives,
        COUNT(*) - SUM(label) AS negatives,
        COUNT(DISTINCT source1_id) AS source1_entities
    FROM read_parquet('{VAL_OUTPUT}')
""").fetchone()

print("===================================")
print("TRAIN / VALIDATION SPLIT COMPLETE")
print("===================================")

print()
print("TRAIN")
print("Rows:", f"{train_stats[0]:,}")
print("Positive:", f"{train_stats[1]:,}")
print("Negative:", f"{train_stats[2]:,}")
print("Source1 entities:", f"{train_stats[3]:,}")

print()
print("VALIDATION")
print("Rows:", f"{val_stats[0]:,}")
print("Positive:", f"{val_stats[1]:,}")
print("Negative:", f"{val_stats[2]:,}")
print("Source1 entities:", f"{val_stats[3]:,}")

print()
print("Outputs:")
print(TRAIN_OUTPUT)
print(VAL_OUTPUT)

con.close()