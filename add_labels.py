import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

FEATURES = "dataset/train/training_features.parquet"
GROUND_TRUTH = "dataset/train/train_ground_truth.tsv"
OUTPUT = "dataset/train/training_features_labeled.parquet"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")

print("Connected to DuckDB.")
print("Loading ground truth...")
print()

# Build positive pair lookup
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE gt_pairs AS

    SELECT
        source1_entity_id AS source1_id,
        TRIM(matched_entity_id) AS candidate_id

    FROM read_csv(
        '{GROUND_TRUTH}',
        delim='\\t',
        header=true,
        quote='\"',
        escape='\"'
    ),
    UNNEST(
        STRING_SPLIT(matched_entity_ids, ',')
    ) AS t(matched_entity_id)

    WHERE matched_entity_ids IS NOT NULL
      AND TRIM(matched_entity_id) <> ''
""")

gt_count = con.execute("""
    SELECT COUNT(*)
    FROM gt_pairs
""").fetchone()[0]

print("Ground-truth positive pairs:", gt_count)

print()
print("Adding labels to candidate pairs...")
print()

con.execute(f"""
    COPY (
        SELECT
            f.*,

            CASE
                WHEN g.source1_id IS NOT NULL
                THEN 1
                ELSE 0
            END AS label

        FROM read_parquet('{FEATURES}') f

        LEFT JOIN gt_pairs g
            ON f.source1_id = g.source1_id
           AND f.candidate_id = g.candidate_id
    )
    TO '{OUTPUT}'
    (FORMAT PARQUET);
""")

print("Checking labels...")

stats = con.execute(f"""
    SELECT
        label,
        COUNT(*) AS count
    FROM read_parquet('{OUTPUT}')
    GROUP BY label
    ORDER BY label
""").fetchall()

print()

for label, count in stats:
    print(f"Label {label}: {count:,}")

total = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{OUTPUT}')
""").fetchone()[0]

positive = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{OUTPUT}')
    WHERE label = 1
""").fetchone()[0]

print()
print("===================================")
print("LABELING COMPLETE!")
print("===================================")
print("Total rows:", f"{total:,}")
print("Positive matches:", f"{positive:,}")
print("Negative pairs:", f"{total - positive:,}")
print("Output:")
print(OUTPUT)
print("===================================")

con.close()