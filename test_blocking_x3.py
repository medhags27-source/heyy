import duckdb

# ============================================================
# BLOCKING V3 - SMALL SAMPLE TEST
# ============================================================

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

print("=" * 60)
print("BLOCKING V3 - 100,000 SOURCE 1 SAMPLE")
print("=" * 60)

# ------------------------------------------------------------
# 1. Take only 100,000 Source 1 records
# ------------------------------------------------------------

print("\n[1] Selecting 100,000 Source 1 records...")

con.execute("""
CREATE OR REPLACE TABLE s1_sample AS
SELECT *
FROM s1
LIMIT 100000
""")

s1_count = con.execute(
    "SELECT COUNT(*) FROM s1_sample"
).fetchone()[0]

print(f"S1 sample: {s1_count:,}")


# ============================================================
# 2. Create token frequencies
# ============================================================

print("\n[2] Calculating token frequencies...")


con.execute("""
CREATE OR REPLACE TABLE s2_token_frequency_v3 AS
SELECT
    country,
    block_token,
    COUNT(*) AS freq
FROM s2_tokens
GROUP BY country, block_token
""")


# ============================================================
# 3. Select ONE rarest token per S1 entity
# ============================================================

print("\n[3] Selecting one rarest useful token per S1...")


con.execute("""
CREATE OR REPLACE TABLE s1_rare_block_v3 AS

WITH ranked AS (

    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        t.block_token,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq ASC
        ) AS rn

    FROM s1_sample s1

    JOIN s1_tokens t
      ON s1.entity_id = t.entity_id

    JOIN s2_token_frequency_v3 f
      ON t.country = f.country
     AND t.block_token = f.block_token

    WHERE f.freq <= 50
)

SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE rn = 1
""")


block_count = con.execute(
    "SELECT COUNT(*) FROM s1_rare_block_v3"
).fetchone()[0]

print(
    f"S1 entities with a rare blocking token: "
    f"{block_count:,}"
)


# ============================================================
# 4. Generate S2 candidates
# ============================================================

print("\n[4] Generating S2 candidates...")


con.execute("""
CREATE OR REPLACE TABLE v3_candidates_s2 AS

SELECT DISTINCT
    b.source1_id,
    s2.entity_id AS candidate_id,
    'S2' AS source

FROM s1_rare_block_v3 b

JOIN s2_tokens s2
  ON b.country = s2.country
 AND b.block_token = s2.block_token
""")


s2_candidates = con.execute(
    "SELECT COUNT(*) FROM v3_candidates_s2"
).fetchone()[0]

print(f"S2 candidates: {s2_candidates:,}")


# ============================================================
# 5. S3 token frequencies
# ============================================================

print("\n[5] Calculating S3 token frequencies...")


con.execute("""
CREATE OR REPLACE TABLE s3_token_frequency_v3 AS
SELECT
    country,
    block_token,
    COUNT(*) AS freq
FROM s3_tokens
GROUP BY country, block_token
""")


# ============================================================
# 6. Select one rarest S3-compatible token per S1
# ============================================================

print("\n[6] Selecting rarest S3 blocking token...")


con.execute("""
CREATE OR REPLACE TABLE s1_rare_block_s3_v3 AS

WITH ranked AS (

    SELECT
        s1.entity_id AS source1_id,
        s1.country,
        t.block_token,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY s1.entity_id
            ORDER BY f.freq ASC
        ) AS rn

    FROM s1_sample s1

    JOIN s1_tokens t
      ON s1.entity_id = t.entity_id

    JOIN s3_token_frequency_v3 f
      ON t.country = f.country
     AND t.block_token = f.block_token

    WHERE f.freq <= 50
)

SELECT
    source1_id,
    country,
    block_token
FROM ranked
WHERE rn = 1
""")


# ============================================================
# 7. Generate S3 candidates
# ============================================================

print("\n[7] Generating S3 candidates...")


con.execute("""
CREATE OR REPLACE TABLE v3_candidates_s3 AS

SELECT DISTINCT
    b.source1_id,
    s3.entity_id AS candidate_id,
    'S3' AS source

FROM s1_rare_block_s3_v3 b

JOIN s3_tokens s3
  ON b.country = s3.country
 AND b.block_token = s3.block_token
""")


s3_candidates = con.execute(
    "SELECT COUNT(*) FROM v3_candidates_s3"
).fetchone()[0]

print(f"S3 candidates: {s3_candidates:,}")


# ============================================================
# 8. Combine candidates
# ============================================================

print("\n[8] Combining candidates...")


con.execute("""
CREATE OR REPLACE TABLE v3_candidates AS

SELECT DISTINCT
    source1_id,
    candidate_id,
    source

FROM (
    SELECT *
    FROM v3_candidates_s2

    UNION ALL

    SELECT *
    FROM v3_candidates_s3
)
""")


total_candidates = con.execute(
    "SELECT COUNT(*) FROM v3_candidates"
).fetchone()[0]

print(
    f"\nTOTAL V3 CANDIDATES: "
    f"{total_candidates:,}"
)


# ============================================================
# 9. Ground-truth positives for sample
# ============================================================

print("\n[9] Calculating ground-truth positives...")


con.execute("""
CREATE OR REPLACE TABLE v3_true_pairs AS

SELECT DISTINCT
    g.source1_entity_id AS source1_id,
    TRIM(x.candidate_id) AS candidate_id

FROM ground_truth g

JOIN s1_sample s
  ON g.source1_entity_id = s.entity_id

CROSS JOIN UNNEST(
    string_split(
        COALESCE(g.matched_entity_ids, ''),
        ','
    )
) AS x(candidate_id)

WHERE TRIM(x.candidate_id) <> ''
""")


true_pairs = con.execute(
    "SELECT COUNT(*) FROM v3_true_pairs"
).fetchone()[0]

print(
    f"Ground-truth positives in sample: "
    f"{true_pairs:,}"
)


# ============================================================
# 10. How many positives did blocking capture?
# ============================================================

print("\n[10] Checking candidate recall...")


captured = con.execute("""
SELECT COUNT(*)

FROM v3_true_pairs t

JOIN v3_candidates c
  ON t.source1_id = c.source1_id
 AND t.candidate_id = c.candidate_id
""").fetchone()[0]


print(
    f"Captured true pairs: "
    f"{captured:,}"
)


if true_pairs > 0:

    recall = captured / true_pairs

    print(
        f"Candidate recall: "
        f"{recall:.4%}"
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("V3 SMALL-SAMPLE TEST FINISHED")
print("=" * 60)

print(f"S1 sample       : {s1_count:,}")
print(f"S2 candidates   : {s2_candidates:,}")
print(f"S3 candidates   : {s3_candidates:,}")
print(f"Total candidates: {total_candidates:,}")
print(f"True positives  : {true_pairs:,}")
print(f"Captured        : {captured:,}")

if true_pairs > 0:
    print(f"Recall          : {captured / true_pairs:.4%}")

print("\nDO NOT run the full dataset yet.")

con.close()