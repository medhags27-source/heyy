import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

print("Exporting V11 candidates...")

con.execute("""
COPY (
    SELECT source1_id, candidate_id
    FROM v11_candidates
)
TO 'dataset/train/v11_candidates.parquet'
(FORMAT PARQUET)
""")

count = con.execute("""
SELECT COUNT(*)
FROM v11_candidates
""").fetchone()[0]

print("V11 candidates:", count)
print("V11 candidates exported successfully!")

con.close()