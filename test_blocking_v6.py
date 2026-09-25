import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")


# ============================================================
# 1. REUSE V4
# ============================================================

print("\n[1/3] Loading V4 candidates...")

con.execute("""
CREATE OR REPLACE TABLE v6_base AS
SELECT source1_id, candidate_id
FROM v4_candidates
""")

v4_count = con.execute(
    "SELECT COUNT(*) FROM v6_base"
).fetchone()[0]

print("V4 candidates:", v4_count)


# ============================================================
# 2. FREQUENCY-CAPPED FIRST + LAST TOKEN BLOCK
# ============================================================

print("\n[2/3] Frequency-capped first/last-token blocking...")

# Count how often each first+last combination occurs in S2
con.execute("""
CREATE OR REPLACE TABLE s2_firstlast_freq_v6 AS
SELECT
    country,
    first_token,
    last_token,
    COUNT(*) AS freq
FROM s2_firstlast_v5
WHERE first_token IS NOT NULL
  AND last_token IS NOT NULL
  AND first_token <> ''
  AND last_token <> ''
GROUP BY
    country,
    first_token,
    last_token
""")


# Count how often each first+last combination occurs in S3
con.execute("""
CREATE OR REPLACE TABLE s3_firstlast_freq_v6 AS
SELECT
    country,
    first_token,
    last_token,
    COUNT(*) AS freq
FROM s3_firstlast_v5
WHERE first_token IS NOT NULL
  AND last_token IS NOT NULL
  AND first_token <> ''
  AND last_token <> ''
GROUP BY
    country,
    first_token,
    last_token
""")


# Generate only rare first+last combinations
con.execute("""
CREATE OR REPLACE TABLE v6_firstlast AS

SELECT DISTINCT
    s1.source1_id,
    s2.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s2_firstlast_v5 s2
    ON s1.country = s2.country
   AND s1.first_token = s2.first_token
   AND s1.last_token = s2.last_token
JOIN s2_firstlast_freq_v6 f
    ON s2.country = f.country
   AND s2.first_token = f.first_token
   AND s2.last_token = f.last_token
WHERE f.freq <= 25

UNION

SELECT DISTINCT
    s1.source1_id,
    s3.entity_id AS candidate_id
FROM s1_firstlast_v5 s1
JOIN s3_firstlast_v5 s3
    ON s1.country = s3.country
   AND s1.first_token = s3.first_token
   AND s1.last_token = s3.last_token
JOIN s3_firstlast_freq_v6 f
    ON s3.country = f.country
   AND s3.first_token = f.first_token
   AND s3.last_token = f.last_token
WHERE f.freq <= 25
""")

firstlast_count = con.execute(
    "SELECT COUNT(*) FROM v6_firstlast"
).fetchone()[0]

print("Rare first/last candidates:", firstlast_count)


# ============================================================
# 3. FREQUENCY-CAPPED ADDRESS PREFIX
# ============================================================

print("\n[3/3] Frequency-capped address-prefix blocking...")

# Reuse the address-prefix tables from V5.
# Only keep prefixes that occur <=25 times.

con.execute("""
CREATE OR REPLACE TABLE v6_address_prefix AS

SELECT DISTINCT
    s1.source1_id,
    s2.entity_id AS candidate_id
FROM s1_address_prefix_v5 s1
JOIN s2_address_prefix_v5 s2
    ON s1.country = s2.country
   AND s1.address_prefix = s2.address_prefix
JOIN s2_addrprefix_freq_v5 f
    ON s2.country = f.country
   AND s2.address_prefix = f.address_prefix
WHERE s1.address_prefix <> ''
  AND f.freq <= 25

UNION

SELECT DISTINCT
    s1.source1_id,
    s3.entity_id AS candidate_id
FROM s1_address_prefix_v5 s1
JOIN s3_address_prefix_v5 s3
    ON s1.country = s3.country
   AND s1.address_prefix = s3.address_prefix
JOIN s3_addrprefix_freq_v5 f
    ON s3.country = f.country
   AND s3.address_prefix = f.address_prefix
WHERE s1.address_prefix <> ''
  AND f.freq <= 25
""")

address_count = con.execute(
    "SELECT COUNT(*) FROM v6_address_prefix"
).fetchone()[0]

print("Rare address-prefix candidates:", address_count)


# ============================================================
# 4. COMBINE
# ============================================================

print("\nCombining V6 blocks...")

con.execute("""
CREATE OR REPLACE TABLE v6_candidates AS

SELECT source1_id, candidate_id
FROM v6_base

UNION

SELECT source1_id, candidate_id
FROM v6_firstlast

UNION

SELECT source1_id, candidate_id
FROM v6_address_prefix
""")

total_candidates = con.execute(
    "SELECT COUNT(*) FROM v6_candidates"
).fetchone()[0]

print("TOTAL V6 CANDIDATES:", total_candidates)


# ============================================================
# 5. GROUND TRUTH
# ============================================================

print("\nLoading ground truth...")

con.execute("""
CREATE OR REPLACE TABLE v6_true_pairs AS
SELECT DISTINCT
    source1_entity_id AS source1_id,
    UNNEST(STRING_SPLIT(matched_entity_ids, ',')) AS candidate_id
FROM ground_truth
WHERE matched_entity_ids IS NOT NULL
  AND matched_entity_ids <> ''
  AND source1_entity_id IN (
      SELECT entity_id
      FROM s1_sample_v5
  )
""")

true_pairs = con.execute(
    "SELECT COUNT(*) FROM v6_true_pairs"
).fetchone()[0]

print("TRUE PAIRS IN SAMPLE:", true_pairs)


# ============================================================
# 6. OVERALL RECALL
# ============================================================

captured = con.execute("""
SELECT COUNT(*)
FROM v6_true_pairs t
JOIN v6_candidates c
    ON t.source1_id = c.source1_id
   AND t.candidate_id = c.candidate_id
""").fetchone()[0]

recall = captured / true_pairs if true_pairs else 0


print("\n========================================")
print("V6 BLOCKING RESULTS")
print("========================================")
print("S1 sample:        ", 100000)
print("True pairs:        ", true_pairs)
print("Candidates:        ", total_candidates)
print("Captured:          ", captured)
print("Candidate recall:  ", round(recall * 100, 2), "%")
print("========================================")


# ============================================================
# 7. CONTRIBUTION OF NEW BLOCKS
# ============================================================

print("\nNew-block contribution:")

for name in ["v6_firstlast", "v6_address_prefix"]:

    count = con.execute(f"""
        SELECT COUNT(*)
        FROM v6_true_pairs t
        JOIN {name} c
            ON t.source1_id = c.source1_id
           AND t.candidate_id = c.candidate_id
    """).fetchone()[0]

    block_recall = count / true_pairs if true_pairs else 0

    print(
        f"{name:20s}: "
        f"{count:8d} captured | "
        f"{block_recall * 100:6.2f}% recall"
    )


print("\nDONE.")