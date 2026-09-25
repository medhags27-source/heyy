import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

con.execute("SET memory_limit='3GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

print("Connected to DuckDB.")


# ============================================================
# V12 — CONTROLLED 3-CHARACTER NAME N-GRAM BLOCKING
# ============================================================
#
# BASE:
#   V11 candidates
#
# NEW BLOCK:
#   country
#   +
#   shared 3-character name gram
#   +
#   target gram frequency <= 100
#
# Maximum 3 useful grams per S1.
#
# This is NOT the old unrestricted 109M-gram approach.
# ============================================================


# ============================================================
# 1. LOAD V11 AS BASE
# ============================================================

print("\n[1/9] Loading V11 candidates as base...")

con.execute("""
CREATE OR REPLACE TABLE v12_base AS
SELECT DISTINCT
    source1_id,
    candidate_id
FROM v11_candidates
""")

base_count = con.execute("""
SELECT COUNT(*)
FROM v12_base
""").fetchone()[0]

print("V11 base candidates:", base_count)


# ============================================================
# 2. CREATE NORMALIZED NAME STRINGS
# ============================================================
#
# We use name_normalized.
#
# Remove spaces and non-alphanumeric characters so:
#
#   "optimal semiconductor"
#
# can generate character sequences continuously.
#
# Example:
#
#   optimal
#   opt
#   pti
#   tim
#   ima
#   mal
#   ...
#
# ============================================================

print("\n[2/9] Preparing normalized business names...")


con.execute("""
CREATE OR REPLACE TABLE s1_names_v12 AS
SELECT
    entity_id AS source1_id,
    country,
    REGEXP_REPLACE(
        LOWER(CAST(name_normalized AS VARCHAR)),
        '[^a-z0-9]',
        '',
        'g'
    ) AS clean_name
FROM s1_sample_v5
WHERE name_normalized IS NOT NULL
  AND LENGTH(
        REGEXP_REPLACE(
            LOWER(CAST(name_normalized AS VARCHAR)),
            '[^a-z0-9]',
            '',
            'g'
        )
      ) >= 3
""")


con.execute("""
CREATE OR REPLACE TABLE s2_names_v12 AS
SELECT
    entity_id,
    country,
    REGEXP_REPLACE(
        LOWER(CAST(name_normalized AS VARCHAR)),
        '[^a-z0-9]',
        '',
        'g'
    ) AS clean_name
FROM s2
WHERE name_normalized IS NOT NULL
  AND LENGTH(
        REGEXP_REPLACE(
            LOWER(CAST(name_normalized AS VARCHAR)),
            '[^a-z0-9]',
            '',
            'g'
        )
      ) >= 3
""")


con.execute("""
CREATE OR REPLACE TABLE s3_names_v12 AS
SELECT
    entity_id,
    country,
    REGEXP_REPLACE(
        LOWER(CAST(name_normalized AS VARCHAR)),
        '[^a-z0-9]',
        '',
        'g'
    ) AS clean_name
FROM s3
WHERE name_normalized IS NOT NULL
  AND LENGTH(
        REGEXP_REPLACE(
            LOWER(CAST(name_normalized AS VARCHAR)),
            '[^a-z0-9]',
            '',
            'g'
        )
      ) >= 3
""")


print(
    "S1 names:",
    con.execute("SELECT COUNT(*) FROM s1_names_v12").fetchone()[0]
)

print(
    "S2 names:",
    con.execute("SELECT COUNT(*) FROM s2_names_v12").fetchone()[0]
)

print(
    "S3 names:",
    con.execute("SELECT COUNT(*) FROM s3_names_v12").fetchone()[0]
)


# ============================================================
# 3. EXTRACT 3-CHARACTER NAME GRAMS
# ============================================================
#
# We generate all 3-character windows.
#
# IMPORTANT:
# The frequency filtering happens immediately afterward.
# ============================================================

print("\n[3/9] Extracting 3-character name grams...")


con.execute("""
CREATE OR REPLACE TABLE s1_namegrams_v12 AS
SELECT DISTINCT
    source1_id,
    country,
    SUBSTR(clean_name, i, 3) AS gram
FROM s1_names_v12,
     GENERATE_SERIES(
         1,
         LENGTH(clean_name) - 2
     ) AS gs(i)
WHERE LENGTH(clean_name) >= 3
""")


con.execute("""
CREATE OR REPLACE TABLE s2_namegrams_v12 AS
SELECT DISTINCT
    entity_id,
    country,
    SUBSTR(clean_name, i, 3) AS gram
FROM s2_names_v12,
     GENERATE_SERIES(
         1,
         LENGTH(clean_name) - 2
     ) AS gs(i)
WHERE LENGTH(clean_name) >= 3
""")


con.execute("""
CREATE OR REPLACE TABLE s3_namegrams_v12 AS
SELECT DISTINCT
    entity_id,
    country,
    SUBSTR(clean_name, i, 3) AS gram
FROM s3_names_v12,
     GENERATE_SERIES(
         1,
         LENGTH(clean_name) - 2
     ) AS gs(i)
WHERE LENGTH(clean_name) >= 3
""")


print(
    "S1 name-gram rows:",
    con.execute("SELECT COUNT(*) FROM s1_namegrams_v12").fetchone()[0]
)

print(
    "S2 name-gram rows:",
    con.execute("SELECT COUNT(*) FROM s2_namegrams_v12").fetchone()[0]
)

print(
    "S3 name-gram rows:",
    con.execute("SELECT COUNT(*) FROM s3_namegrams_v12").fetchone()[0]
)


# ============================================================
# 4. FREQUENCY-CAP THE GRAMS
# ============================================================
#
# Common grams such as:
#
#   inc
#   the
#   ent
#   ion
#
# can produce enormous candidate sets.
#
# We only allow grams occurring in <= 100 target entities
# within the same country.
# ============================================================

print("\n[4/9] Calculating 3-gram frequencies...")


con.execute("""
CREATE OR REPLACE TABLE s2_gram_freq_v12 AS
SELECT
    country,
    gram,
    COUNT(DISTINCT entity_id) AS freq
FROM s2_namegrams_v12
GROUP BY country, gram
""")


con.execute("""
CREATE OR REPLACE TABLE s3_gram_freq_v12 AS
SELECT
    country,
    gram,
    COUNT(DISTINCT entity_id) AS freq
FROM s3_namegrams_v12
GROUP BY country, gram
""")


GRAM_FREQ_CAP = 100

print(
    "3-gram frequency cap:",
    GRAM_FREQ_CAP
)


# ============================================================
# 5. SELECT RAREST USEFUL GRAMS FOR EACH S1
# ============================================================
#
# Each S1 gets at most 3 grams.
#
# Rarer gram = more selective blocking key.
# ============================================================

print("\n[5/9] Selecting rare useful grams...")


# ------------------------------------------------------------
# S1 -> S2
# ------------------------------------------------------------

con.execute(f"""
CREATE OR REPLACE TABLE s1_gram_keys_s2_v12 AS

WITH ranked AS (

    SELECT
        g.source1_id,
        g.country,
        g.gram,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY g.source1_id
            ORDER BY
                f.freq ASC,
                g.gram
        ) AS rn

    FROM s1_namegrams_v12 AS g

    JOIN s2_gram_freq_v12 AS f
        ON g.country = f.country
        AND g.gram = f.gram

    WHERE f.freq <= {GRAM_FREQ_CAP}
)

SELECT
    source1_id,
    country,
    gram
FROM ranked
WHERE rn <= 3
""")


# ------------------------------------------------------------
# S1 -> S3
# ------------------------------------------------------------

con.execute(f"""
CREATE OR REPLACE TABLE s1_gram_keys_s3_v12 AS

WITH ranked AS (

    SELECT
        g.source1_id,
        g.country,
        g.gram,
        f.freq,

        ROW_NUMBER() OVER (
            PARTITION BY g.source1_id
            ORDER BY
                f.freq ASC,
                g.gram
        ) AS rn

    FROM s1_namegrams_v12 AS g

    JOIN s3_gram_freq_v12 AS f
        ON g.country = f.country
        AND g.gram = f.gram

    WHERE f.freq <= {GRAM_FREQ_CAP}
)

SELECT
    source1_id,
    country,
    gram
FROM ranked
WHERE rn <= 3
""")


s1_s2_gram_keys = con.execute("""
SELECT COUNT(*)
FROM s1_gram_keys_s2_v12
""").fetchone()[0]

s1_s3_gram_keys = con.execute("""
SELECT COUNT(*)
FROM s1_gram_keys_s3_v12
""").fetchone()[0]


print(
    "S1 -> S2 selected grams:",
    s1_s2_gram_keys
)

print(
    "S1 -> S3 selected grams:",
    s1_s3_gram_keys
)


# ============================================================
# 6. GENERATE N-GRAM CANDIDATES
# ============================================================

print("\n[6/9] Generating 3-gram candidates...")


# ------------------------------------------------------------
# S2
# ------------------------------------------------------------

print("Generating S2 3-gram candidates...")


con.execute("""
CREATE OR REPLACE TABLE v12_ngram_s2 AS

SELECT DISTINCT
    a.source1_id,
    b.entity_id AS candidate_id

FROM s1_gram_keys_s2_v12 AS a

JOIN s2_namegrams_v12 AS b
    ON a.country = b.country
    AND a.gram = b.gram
""")


s2_ngram_count = con.execute("""
SELECT COUNT(*)
FROM v12_ngram_s2
""").fetchone()[0]


print(
    "S2 3-gram candidates:",
    s2_ngram_count
)


# ------------------------------------------------------------
# S3
# ------------------------------------------------------------

print("Generating S3 3-gram candidates...")


con.execute("""
CREATE OR REPLACE TABLE v12_ngram_s3 AS

SELECT DISTINCT
    a.source1_id,
    b.entity_id AS candidate_id

FROM s1_gram_keys_s3_v12 AS a

JOIN s3_namegrams_v12 AS b
    ON a.country = b.country
    AND a.gram = b.gram
""")


s3_ngram_count = con.execute("""
SELECT COUNT(*)
FROM v12_ngram_s3
""").fetchone()[0]


print(
    "S3 3-gram candidates:",
    s3_ngram_count
)


# ------------------------------------------------------------
# Combine S2 + S3
# ------------------------------------------------------------

con.execute("""
CREATE OR REPLACE TABLE v12_ngram_candidates AS

SELECT
    source1_id,
    candidate_id
FROM v12_ngram_s2

UNION

SELECT
    source1_id,
    candidate_id
FROM v12_ngram_s3
""")


ngram_count = con.execute("""
SELECT COUNT(*)
FROM v12_ngram_candidates
""").fetchone()[0]


print(
    "TOTAL 3-gram candidates:",
    ngram_count
)


# ============================================================
# 7. COMBINE V11 + V12
# ============================================================

print("\n[7/9] Combining V11 + 3-gram candidates...")


con.execute("""
CREATE OR REPLACE TABLE v12_candidates AS

SELECT
    source1_id,
    candidate_id
FROM v12_base

UNION

SELECT
    source1_id,
    candidate_id
FROM v12_ngram_candidates
""")


total_candidates = con.execute("""
SELECT COUNT(*)
FROM v12_candidates
""").fetchone()[0]


print(
    "TOTAL V12 CANDIDATES:",
    total_candidates
)


# ============================================================
# 8. GROUND TRUTH + RECALL
# ============================================================

print("\n[8/9] Scoring V12 recall...")


con.execute("""
CREATE OR REPLACE TABLE v12_true_pairs AS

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
FROM v12_true_pairs
""").fetchone()[0]


# ------------------------------------------------------------
# V11 captured
# ------------------------------------------------------------

v11_captured = con.execute("""
SELECT COUNT(*)

FROM v12_true_pairs AS t

JOIN v11_candidates AS v11
    ON t.source1_id = v11.source1_id
    AND t.candidate_id = v11.candidate_id
""").fetchone()[0]


v11_recall = (
    v11_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# V12 captured
# ------------------------------------------------------------

v12_captured = con.execute("""
SELECT COUNT(*)

FROM v12_true_pairs AS t

JOIN v12_candidates AS v12
    ON t.source1_id = v12.source1_id
    AND t.candidate_id = v12.candidate_id
""").fetchone()[0]


v12_recall = (
    v12_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# ALL true pairs captured by 3-gram block
# ------------------------------------------------------------

ngram_captured = con.execute("""
SELECT COUNT(*)

FROM v12_true_pairs AS t

JOIN v12_ngram_candidates AS n
    ON t.source1_id = n.source1_id
    AND t.candidate_id = n.candidate_id
""").fetchone()[0]


ngram_recall = (
    ngram_captured / true_pairs
    if true_pairs else 0
)


# ------------------------------------------------------------
# NEW true pairs captured ONLY by V12
# ------------------------------------------------------------

new_pairs = con.execute("""
SELECT COUNT(*)

FROM v12_true_pairs AS t

JOIN v12_ngram_candidates AS n
    ON t.source1_id = n.source1_id
    AND t.candidate_id = n.candidate_id

LEFT JOIN v11_candidates AS v11
    ON t.source1_id = v11.source1_id
    AND t.candidate_id = v11.candidate_id

WHERE v11.source1_id IS NULL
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
print("       V12 BLOCKING RESULTS")
print("========================================")

print(f"True pairs:                 {true_pairs:,}")

print()
print(f"V11 candidates:             {base_count:,}")
print(f"3-gram candidates:          {ngram_count:,}")
print(f"TOTAL V12 candidates:       {total_candidates:,}")

print()
print(f"V11 captured:               {v11_captured:,}")
print(f"V11 recall:                 {v11_recall * 100:.2f}%")

print()
print(f"V12 captured:               {v12_captured:,}")
print(f"V12 recall:                 {v12_recall * 100:.2f}%")

print()
print(f"3-gram block captured:      {ngram_captured:,}")
print(f"3-gram block recall:        {ngram_recall * 100:.2f}%")

print()
print(f"NEW pairs from V12:         {new_pairs:,}")

print(
    f"Incremental recall:         "
    f"{incremental_recall * 100:.2f}%"
)

print()
print(
    f"Recall improvement:         "
    f"{(v12_recall - v11_recall) * 100:.2f} percentage points"
)

print("========================================")


# ============================================================
# 9. REMAINING MISSED PAIRS
# ============================================================

print("\n[9/9] Inspecting remaining missed pairs...")


remaining_missed = true_pairs - v12_captured

print(
    f"\nMissed true pairs after V12: "
    f"{remaining_missed:,}"
)


missed = con.execute("""
SELECT
    t.source1_id,
    t.candidate_id

FROM v12_true_pairs AS t

LEFT JOIN v12_candidates AS c
    ON t.source1_id = c.source1_id
    AND t.candidate_id = c.candidate_id

WHERE c.source1_id IS NULL

LIMIT 20
""").fetchall()


print(
    f"\nShowing up to {len(missed)} remaining missed pairs:\n"
)


for s1_id, cand_id in missed:

    row1 = con.execute("""
        SELECT
            name_normalized,
            country,
            business_address
        FROM s1_sample_v5
        WHERE entity_id = ?
    """, [s1_id]).fetchone()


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
print("V12 CONTROLLED 3-GRAM BLOCK COMPLETE")
print("========================================")

print("""
Next:
1. Compare V11 vs V12 recall.
2. Check 3-gram candidate count.
3. Check NEW pairs captured.
4. Inspect remaining misses.
5. Decide whether V12 is worth keeping.
""")