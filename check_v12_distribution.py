import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

result = con.execute("""
SELECT
    AVG(candidate_count) AS avg_candidates_per_s1,
    MEDIAN(candidate_count) AS median_candidates_per_s1,
    QUANTILE_CONT(candidate_count, 0.95) AS p95_candidates_per_s1,
    QUANTILE_CONT(candidate_count, 0.99) AS p99_candidates_per_s1,
    MAX(candidate_count) AS max_candidates_per_s1
FROM (
    SELECT
        source1_id,
        COUNT(*) AS candidate_count
    FROM v12_candidates
    GROUP BY source1_id
)
""").fetchone()

print("V12 candidate distribution:")
print("Average :", result[0])
print("Median  :", result[1])
print("P95     :", result[2])
print("P99     :", result[3])
print("Maximum :", result[4])

con.close()