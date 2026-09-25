import duckdb

DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)

# Take only 100 candidate pairs for testing
pairs = con.execute("""
    SELECT source1_id, candidate_id
    FROM v11_candidates
    LIMIT 100
""").fetchdf()

print("\n=== 100 SAMPLE CANDIDATE PAIRS ===")
print(pairs.head(10))

# Check how many candidates exist in S2
s2_count = con.execute("""
    SELECT COUNT(*)
    FROM pairs
    JOIN train_source2 s2
      ON pairs.candidate_id = s2.entity_id
""").fetchone()[0]

# Check how many candidates exist in S3
s3_count = con.execute("""
    SELECT COUNT(*)
    FROM pairs
    JOIN train_source3 s3
      ON pairs.candidate_id = s3.entity_id
""").fetchone()[0]

print("\nCandidates found in S2:", s2_count)
print("Candidates found in S3:", s3_count)

con.close()