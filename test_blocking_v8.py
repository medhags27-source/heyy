import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")


# ============================================================
# V11 — ADDRESS TOKEN BLOCKING
# ============================================================
#
# Goal:
# Catch matches where the business name is badly corrupted,
# abbreviated, transliterated, or completely different, but
# the address contains strong overlapping tokens.
#
# Example:
#
# S1:
# C1/37 First Floor Ardee City Sector 52 Gurugram
#
# S3:
# First Floor Ardee City Sector 52 Gurugram C1/37
#
# Shared address tokens can recover this even if names differ.
#
# V11 BASE = V10 candidates
# ============================================================


# ============================================================
# 1. LOAD V10 AS BASE
# ============================================================

print("\n[1/8] Loading V10 candidates as base...")

con.execute("""
CREATE OR REPLACE TABLE v11_base AS
SELECT DISTINCT
    source1_id,
    candidate_id
FROM v10_candidates
""")

base_count = con.execute("""
SELECT COUNT(*)
FROM v11_base
""").fetchone()[0]

print("V10 base candidates:", base_count)


# ============================================================
# 2. CREATE ADDRESS TOKENS
# ============================================================
#
# We normalize the address into alphanumeric tokens.
#
# Example:
#
# "C1/37, First Floor, Ardee City, Sector 52"
#
# becomes approximately:
#
# c1
# 37
# first
# floor
# ardee
# city
# sector
# 52
#
# We later remove short/common tokens.
# ============================================================

print("\n[2/8] Extracting address tokens...")


# ------------------------------------------------------------
# S1
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE s1_address_tokens_v11 AS
SELECT DISTINCT
    s.entity_id AS source1_id,
    s.country,
    LOWER(token) AS address_token
FROM s1_sample_v5 AS s
CROSS JOIN UNNEST(
    REGEXP_EXTRACT_ALL(
        CAST(s.business_address AS VARCHAR),
        '[A-Za-z0-9]{4,}'
    )
) AS t(token)
WHERE s.business_address IS NOT NULL
  AND LENGTH(token) >= 4
""")


# ------------------------------------------------------------
# S2
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE s2_address_tokens_v11 AS
SELECT DISTINCT
    s.entity_id,
    s.country,
    LOWER(token) AS address_token
FROM s2 AS s
CROSS JOIN UNNEST(
    REGEXP_EXTRACT_ALL(
        CAST(s.business_address AS VARCHAR),
        '[A-Za-z0-9]{4,}'
    )
) AS t(token)
WHERE s.business_address IS NOT NULL
  AND LENGTH(token) >= 4
""")


# ------------------------------------------------------------
# S3
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE s3_address_tokens_v11 AS
SELECT DISTINCT
    s.entity_id,
    s.country,
    LOWER(token) AS address_token
FROM s3 AS s
CROSS JOIN UNNEST(
    REGEXP_EXTRACT_ALL(
        CAST(s.business_address AS VARCHAR),
        '[A-Za-z0-9]{4,}'
    )
) AS t(token)
WHERE s.business_address IS NOT NULL
  AND LENGTH(token) >= 4
""")


s1_token_rows = con.execute("""
SELECT COUNT(*)
FROM s1_address_tokens_v11
""").fetchone()[0]

s2_token_rows = con.execute("""
SELECT COUNT(*)
FROM s2_address_tokens_v11
""").fetchone()[0]

s3_token_rows = con.execute("""
SELECT COUNT(*)
FROM s3_address_tokens_v11
""").fetchone()[0]


print("S1 address-token rows:", s1_token_rows)
print("S2 address-token rows:", s2_token_rows)
print("S3 address-token rows:", s3_token_rows)


# ============================================================
# 3. TARGET TOKEN FREQUENCY
# ============================================================
#
# Very common address words are weak blockers.
#
# Example:
# road
# street
# city
# floor
#
# We therefore keep only tokens appearing in <= 100 target
# entities within the same country.
# ============================================================

print("\n[3/8] Calculating address-token frequencies...")


con.execute("""
CREATE OR REPLACE TABLE s2_address_token_freq_v11 AS
SELECT
    country,
    address_token,
    COUNT(DISTINCT entity_id) AS freq
FROM s2_address_tokens_v11
GROUP BY country, address_token
""")


con.execute("""
CREATE OR REPLACE TABLE s3_address_token_freq_v11 AS
SELECT
    country,
    address_token,
    COUNT(DISTINCT entity_id) AS freq
FROM s3_address_tokens_v11
GROUP BY country, address_token
""")


ADDRESS_TOKEN_FREQ_CAP = 100

print(
    "Address-token frequency cap:",
    ADDRESS_TOKEN_FREQ_CAP
)


# ============================================================
# 4. SELECT RAREST USEFUL ADDRESS TOKENS FOR EACH S1
# ============================================================
#
# Each S1 gets at most 3 useful address tokens.
#
# We rank tokens by their frequency in the TARGET source.
#
# Rare token = stronger blocking signal.
# ============================================================

print("\n[4/8] Selecting rare address tokens...")


# ------------------------------------------------------------
# S1 -> S2 useful tokens
# ------------------------------------------------------------

con.execute(f"""
CREATE OR REPLACE TABLE s1_address_keys_s2_v11 AS

WITH candidates AS (

    SELECT
        a.source1_id,
        a.country,
        a.address_token,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY a.source1_id
            ORDER BY
                f.freq ASC,
                LENGTH(a.address_token) DESC,
                a.address_token
        ) AS rn

    FROM s1_address_tokens_v11 AS a

    JOIN s2_address_token_freq_v11 AS f
        ON a.country = f.country
        AND a.address_token = f.address_token

    WHERE f.freq <= {ADDRESS_TOKEN_FREQ_CAP}
)

SELECT
    source1_id,
    country,
    address_token
FROM candidates
WHERE rn <= 3
""")


# ------------------------------------------------------------
# S1 -> S3 useful tokens
# ------------------------------------------------------------

con.execute(f"""
CREATE OR REPLACE TABLE s1_address_keys_s3_v11 AS

WITH candidates AS (

    SELECT
        a.source1_id,
        a.country,
        a.address_token,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY a.source1_id
            ORDER BY
                f.freq ASC,
                LENGTH(a.address_token) DESC,
                a.address_token
        ) AS rn

    FROM s1_address_tokens_v11 AS a

    JOIN s3_address_token_freq_v11 AS f
        ON a.country = f.country
        AND a.address_token = f.address_token

    WHERE f.freq <= {ADDRESS_TOKEN_FREQ_CAP}
)

SELECT
    source1_id,
    country,
    address_token
FROM candidates
WHERE rn <= 3
""")


s1_s2_keys = con.execute("""
SELECT COUNT(*)
FROM s1_address_keys_s2_v11
""").fetchone()[0]

s1_s3_keys = con.execute("""
SELECT COUNT(*)
FROM s1_address_keys_s3_v11
""").fetchone()[0]


print("S1 -> S2 address keys:", s1_s2_keys)
print("S1 -> S3 address keys:", s1_s3_keys)


# ============================================================
# 5. GENERATE ADDRESS-TOKEN CANDIDATES
# ============================================================

print("\n[5/8] Generating address-token candidates...")


# ------------------------------------------------------------
# S2 candidates
# ------------------------------------------------------------

print("Generating S2 address-token candidates...")


con.execute("""
CREATE OR REPLACE TABLE v11_address_s2 AS

SELECT DISTINCT
    a.source1_id,
    b.entity_id AS candidate_id

FROM s1_address_keys_s2_v11 AS a

JOIN s2_address_tokens_v11 AS b
    ON a.country = b.country
    AND a.address_token = b.address_token
""")


s2_address_candidates = con.execute("""
SELECT COUNT(*)
FROM v11_address_s2
""").fetchone()[0]


print(
    "S2 address-token candidates:",
    s2_address_candidates
)


# ------------------------------------------------------------
# S3 candidates
# ------------------------------------------------------------

print("Generating S3 address-token candidates...")


con.execute("""
CREATE OR REPLACE TABLE v11_address_s3 AS

SELECT DISTINCT
    a.source1_id,
    b.entity_id AS candidate_id

FROM s1_address_keys_s3_v11 AS a

JOIN s3_address_tokens_v11 AS b
    ON a.country = b.country
    AND a.address_token = b.address_token
""")


s3_address_candidates = con.execute("""
SELECT COUNT(*)
FROM v11_address_s3
""").fetchone()[0]


print(
    "S3 address-token candidates:",
    s3_address_candidates
)


# ------------------------------------------------------------
# Combine S2 + S3
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE v11_address_candidates AS

SELECT
    source1_id,
    candidate_id
FROM v11_address_s2

UNION

SELECT
    source1_id,
    candidate_id
FROM v11_address_s3
""")


address_candidate_count = con.execute("""
SELECT COUNT(*)
FROM v11_address_candidates
""").fetchone()[0]


print(
    "TOTAL address-token candidates:",
    address_candidate_count
)


# ============================================================
# 6. COMBINE V10 + V11
# ============================================================

print("\n[6/8] Combining V10 + address-token candidates...")


con.execute("""
CREATE OR REPLACE TABLE v11_candidates AS

SELECT
    source1_id,
    candidate_id
FROM v11_base

UNION

SELECT
    source1_id,
    candidate_id
FROM v11_address_candidates
""")


total_candidates = con.execute("""
SELECT COUNT(*)
FROM v11_candidates
""").fetchone()[0]


print(
    "TOTAL V11 CANDIDATES:",
    total_candidates
)


# ============================================================
# 7. GROUND TRUTH + RECALL
# ============================================================

print("\n[7/8] Scoring V11 recall...")


con.execute("""
CREATE OR REPLACE TABLE v11_true_pairs AS

SELECT DISTINCT
    source1_entity_id AS source1_id,

    UNNEST(
        STRING_SPLIT(
            matched_entity_ids,
            ','
        )
    ) AS candidate_id

FROM ground_truth

WHERE matched_entity_ids IS NOT NULL
  AND matched_entity_ids <> ''

  AND source1_entity_id IN (
      SELECT entity_id
      FROM s1_sample_v5
  )
""")


true_pairs = con.execute("""
SELECT COUNT(*)
FROM v11_true_pairs
""").fetchone()[0]


# ------------------------------------------------------------
# V10 captured
# ------------------------------------------------------------

v10_captured = con.execute("""
SELECT COUNT(*)

FROM v11_true_pairs AS t

JOIN v10_candidates AS v10
    ON t.source1_id = v10.source1_id
    AND t.candidate_id = v10.candidate_id
""").fetchone()[0]


v10_recall = (
    v10_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# V11 captured
# ------------------------------------------------------------

v11_captured = con.execute("""
SELECT COUNT(*)

FROM v11_true_pairs AS t

JOIN v11_candidates AS v11
    ON t.source1_id = v11.source1_id
    AND t.candidate_id = v11.candidate_id
""").fetchone()[0]


v11_recall = (
    v11_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# ALL pairs captured by address-token block
# ------------------------------------------------------------

address_captured = con.execute("""
SELECT COUNT(*)

FROM v11_true_pairs AS t

JOIN v11_address_candidates AS a
    ON t.source1_id = a.source1_id
    AND t.candidate_id = a.candidate_id
""").fetchone()[0]


address_recall = (
    address_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# NEW pairs captured by V11 address block
# ------------------------------------------------------------

new_pairs = con.execute("""
SELECT COUNT(*)

FROM v11_true_pairs AS t

JOIN v11_address_candidates AS a
    ON t.source1_id = a.source1_id
    AND t.candidate_id = a.candidate_id

LEFT JOIN v10_candidates AS v10
    ON t.source1_id = v10.source1_id
    AND t.candidate_id = v10.candidate_id

WHERE v10.source1_id IS NULL
""").fetchone()[0]


incremental_recall = (
    new_pairs / true_pairs
    if true_pairs else 0
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("========================================")
print("       V11 BLOCKING RESULTS")
print("========================================")

print(f"True pairs:                 {true_pairs:,}")

print()
print(f"V10 candidates:             {base_count:,}")
print(f"Address-token candidates:   {address_candidate_count:,}")
print(f"TOTAL V11 candidates:       {total_candidates:,}")

print()
print(f"V10 captured:               {v10_captured:,}")
print(f"V10 recall:                 {v10_recall * 100:.2f}%")

print()
print(f"V11 captured:               {v11_captured:,}")
print(f"V11 recall:                 {v11_recall * 100:.2f}%")

print()
print(f"Address block captured:     {address_captured:,}")
print(f"Address block recall:       {address_recall * 100:.2f}%")

print()
print(f"NEW pairs from V11:         {new_pairs:,}")
print(
    f"Incremental recall:         "
    f"{incremental_recall * 100:.2f}%"
)

print()
print(
    f"Recall improvement:         "
    f"{(v11_recall - v10_recall) * 100:.2f} percentage points"
)

print("========================================")


# ============================================================
# 8. REMAINING MISSED PAIRS
# ============================================================

print("\n[8/8] Inspecting remaining missed pairs...")


remaining_missed = true_pairs - v11_captured

print(
    f"\nMissed true pairs after V11: "
    f"{remaining_missed:,}"
)


missed = con.execute("""
SELECT
    t.source1_id,
    t.candidate_id

FROM v11_true_pairs AS t

LEFT JOIN v11_candidates AS c
    ON t.source1_id = c.source1_id
    AND t.candidate_id = c.candidate_id

WHERE c.source1_id IS NULL

LIMIT 20
""").fetchall()


print(
    f"\nShowing up to {len(missed)} remaining missed pairs:\n"
)


for s1_id, cand_id in missed:

    # --------------------------------------------------------
    # S1
    # --------------------------------------------------------

    row1 = con.execute("""
        SELECT
            name_normalized,
            country,
            business_address
        FROM s1_sample_v5
        WHERE entity_id = ?
    """, [s1_id]).fetchone()


    # --------------------------------------------------------
    # S2 OR S3
    # --------------------------------------------------------

    row2 = con.execute("""
        SELECT
            'S2' AS source,
            entity_id,
            name_normalized,
            country,
            business_address
        FROM s2
        WHERE entity_id = ?

        UNION ALL

        SELECT
            'S3' AS source,
            entity_id,
            name_normalized,
            country,
            business_address
        FROM s3
        WHERE entity_id = ?
    """, [cand_id, cand_id]).fetchone()


    print("----------------------------------------")
    print(f"S1[{s1_id}]")
    print(f"    {row1}")

    print(f"MATCH[{cand_id}]")
    print(f"    {row2}")
    print("----------------------------------------")


# ============================================================
# DONE
# ============================================================

print("\n========================================")
print("V11 ADDRESS-TOKEN BLOCK COMPLETE")
print("========================================")

print("""
Next:
1. Compare V10 vs V11 recall.
2. Check NEW pairs captured by V11.
3. Check candidate-count growth.
4. Inspect remaining missed pairs.
5. Decide whether another blocking strategy is needed.
""")