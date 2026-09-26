import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"
OUTPUT = "dataset/train/v11_feature_base.parquet"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")

print("Connected to DuckDB.")
print("Building full V11 feature base...")
print("Candidates: 9,734,075")
print()

query = f"""
COPY (
    WITH candidates AS (
        SELECT source1_id, candidate_id
        FROM read_parquet('dataset/train/v11_candidates.parquet')
    ),

    s2_pairs AS (
        SELECT
            c.source1_id,
            c.candidate_id,
            s1.business_name AS s1_name,
            s1.business_address AS s1_address,
            s1.country AS s1_country,
            s2.business_name AS candidate_name,
            s2.business_address AS candidate_address,
            s2.country AS candidate_country,
            'S2' AS source
        FROM candidates c
        JOIN s1
            ON c.source1_id = s1.entity_id
        JOIN s2
            ON c.candidate_id = s2.entity_id
        WHERE c.candidate_id LIKE 'S2-%'
    ),

    s3_pairs AS (
        SELECT
            c.source1_id,
            c.candidate_id,
            s1.business_name AS s1_name,
            s1.business_address AS s1_address,
            s1.country AS s1_country,
            s3.business_name AS candidate_name,
            s3.business_address AS candidate_address,
            s3.country AS candidate_country,
            'S3' AS source
        FROM candidates c
        JOIN s1
            ON c.source1_id = s1.entity_id
        JOIN s3
            ON c.candidate_id = s3.entity_id
        WHERE c.candidate_id LIKE 'S3-%'
    )

    SELECT * FROM s2_pairs
    UNION ALL
    SELECT * FROM s3_pairs
)
TO '{OUTPUT}'
(FORMAT PARQUET);
"""

print("Running full join...")
print("Please wait...")
print()

con.execute(query)

count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{OUTPUT}')
""").fetchone()[0]

print()
print("===================================")
print("SUCCESS!")
print("Rows created:", count)
print("Expected:", 9734075)
print("Output:", OUTPUT)
print("===================================")

con.close()