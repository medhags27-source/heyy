import os
import csv
import shutil
import time
import hashlib

import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CANDIDATE_FILE = os.path.abspath(
    os.path.join(BASE_DIR, "..", "candidate_pairs_test_v11.parquet")
)

MATCHES_FILE = os.path.join(
    BASE_DIR, "output", "test_predicted_matches.parquet"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")

CANDIDATE_OUTPUT = os.path.join(
    OUTPUT_DIR, "candidate_pairs.tsv"
)

MATCHING_OUTPUT = os.path.join(
    OUTPUT_DIR, "matching_results.tsv"
)

WORK_DIR = os.path.join(
    OUTPUT_DIR, "_finalize_partitions"
)

S1_FILE = os.path.join(
    BASE_DIR, "..", "dataset", "test", "test_source1.tsv"
)


# ============================================================
# SETTINGS
# ============================================================

# More partitions = less RAM per partition.
# 64 is safe for a 16 GB machine.
N_PARTITIONS = 64

BATCH_SIZE = 250_000


# ============================================================
# HELPERS
# ============================================================

def clean_id(x):
    if x is None:
        return ""
    return str(x)


def partition_for(source1_id):
    """
    Stable partition assignment.
    """
    h = hashlib.blake2b(
        clean_id(source1_id).encode("utf-8"),
        digest_size=4
    ).digest()

    return int.from_bytes(h, "little") % N_PARTITIONS


def remove_old_outputs():
    for path in [CANDIDATE_OUTPUT, MATCHING_OUTPUT]:
        if os.path.exists(path):
            os.remove(path)

    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)

    os.makedirs(WORK_DIR, exist_ok=True)


def get_test_source1_ids():
    """
    Read Source 1 IDs only.
    """
    ids = []

    with open(
        S1_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as f:

        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            ids.append(row["entity_id"])

    return ids


# ============================================================
# START
# ============================================================

print("=" * 70)
print("FAST STREAMING FINALIZER")
print("=" * 70)

if not os.path.exists(CANDIDATE_FILE):
    raise FileNotFoundError(CANDIDATE_FILE)

if not os.path.exists(MATCHES_FILE):
    raise FileNotFoundError(MATCHES_FILE)

os.makedirs(OUTPUT_DIR, exist_ok=True)

remove_old_outputs()

print("\nCandidate file:")
print(CANDIDATE_FILE)

print("\nPredicted matches:")
print(MATCHES_FILE)

print("\nPartitions:", N_PARTITIONS)
print("Batch size:", BATCH_SIZE)


# ============================================================
# LOAD SOURCE 1 IDS
# ============================================================

print("\nLoading Source 1 IDs...")

source1_ids = get_test_source1_ids()

source1_set = set(source1_ids)

print(
    f"Source 1 entities: {len(source1_ids):,}"
)


# ============================================================
# PHASE 1
# PARTITION CANDIDATE PARQUET
# ============================================================

print("\n" + "=" * 70)
print("PHASE 1: STREAMING CANDIDATE PARTITIONING")
print("=" * 70)

partition_files = [
    os.path.join(
        WORK_DIR,
        f"candidate_{i:03d}.tsv"
    )
    for i in range(N_PARTITIONS)
]

partition_handles = [
    open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    )
    for path in partition_files
]

partition_writers = [
    csv.writer(
        handle,
        delimiter="\t",
        lineterminator="\n"
    )
    for handle in partition_handles
]

for writer in partition_writers:
    writer.writerow([
        "source1_id",
        "candidate_id"
    ])


candidate_pf = pq.ParquetFile(CANDIDATE_FILE)

processed = 0
candidate_unique_estimate = 0

phase_start = time.time()

try:

    for arrow_batch in candidate_pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[
            "source1_id",
            "candidate_id"
        ]
    ):

        source_ids = arrow_batch.column(
            "source1_id"
        ).to_pylist()

        candidate_ids = arrow_batch.column(
            "candidate_id"
        ).to_pylist()

        for s1, cid in zip(
            source_ids,
            candidate_ids
        ):

            s1 = clean_id(s1)
            cid = clean_id(cid)

            p = partition_for(s1)

            partition_writers[p].writerow([
                s1,
                cid
            ])

        processed += len(source_ids)

        if (
            processed % 5_000_000 < BATCH_SIZE
            or processed == candidate_pf.metadata.num_rows
        ):

            elapsed = time.time() - phase_start

            rate = (
                processed / elapsed
                if elapsed > 0
                else 0
            )

            remaining = (
                candidate_pf.metadata.num_rows - processed
            )

            eta = (
                remaining / rate
                if rate > 0
                else 0
            )

            print(
                f"{processed:,} / "
                f"{candidate_pf.metadata.num_rows:,} "
                f"({processed / candidate_pf.metadata.num_rows * 100:.1f}%) "
                f"| {rate:,.0f} rows/sec "
                f"| ETA {eta / 60:.1f} min"
            )

finally:

    for handle in partition_handles:
        handle.close()


print(
    f"\nCandidate partitioning complete "
    f"in {(time.time() - phase_start) / 60:.2f} min"
)


# ============================================================
# PHASE 2
# CREATE candidate_pairs.tsv
# ============================================================

print("\n" + "=" * 70)
print("PHASE 2: CREATING candidate_pairs.tsv")
print("=" * 70)

candidate_groups = {}

candidate_start = time.time()

with open(
    CANDIDATE_OUTPUT,
    "w",
    encoding="utf-8",
    newline=""
) as out:

    writer = csv.writer(
        out,
        delimiter="\t",
        lineterminator="\n"
    )

    writer.writerow([
        "source1_entity_id",
        "candidate_entity_ids"
    ])

    # Process one partition at a time.
    for p in range(N_PARTITIONS):

        path = partition_files[p]

        print(
            f"\nPartition {p + 1}/{N_PARTITIONS}"
        )

        groups = {}

        with open(
            path,
            "r",
            encoding="utf-8",
            newline=""
        ) as f:

            reader = csv.DictReader(
                f,
                delimiter="\t"
            )

            for row in reader:

                s1 = row["source1_id"]
                cid = row["candidate_id"]

                if s1 not in groups:
                    groups[s1] = set()

                groups[s1].add(cid)

        for s1, candidates in groups.items():

            writer.writerow([
                s1,
                ",".join(sorted(candidates))
            ])

        del groups

        print(
            f"  wrote partition {p + 1}"
        )


# ============================================================
# IMPORTANT:
# candidate output must contain ALL Source 1 entities.
# Add empty rows for S1 entities with no candidates.
# ============================================================

print("\nEnsuring all Source 1 entities are present...")

# Read what was written.
written_ids = set()

with open(
    CANDIDATE_OUTPUT,
    "r",
    encoding="utf-8",
    newline=""
) as f:

    reader = csv.DictReader(
        f,
        delimiter="\t"
    )

    for row in reader:
        written_ids.add(
            row["source1_entity_id"]
        )

missing_ids = source1_set - written_ids

print(
    f"Missing Source 1 rows: {len(missing_ids):,}"
)

if missing_ids:

    # Rebuild the file with missing rows included.
    temp_output = CANDIDATE_OUTPUT + ".tmp"

    with open(
        CANDIDATE_OUTPUT,
        "r",
        encoding="utf-8",
        newline=""
    ) as src, open(
        temp_output,
        "w",
        encoding="utf-8",
        newline=""
    ) as dst:

        reader = csv.DictReader(
            src,
            delimiter="\t"
        )

        writer = csv.writer(
            dst,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow([
            "source1_entity_id",
            "candidate_entity_ids"
        ])

        for row in reader:
            writer.writerow([
                row["source1_entity_id"],
                row["candidate_entity_ids"]
            ])

        for s1 in missing_ids:
            writer.writerow([
                s1,
                ""
            ])

    os.replace(
        temp_output,
        CANDIDATE_OUTPUT
    )

print(
    f"\nCandidate output created in "
    f"{(time.time() - candidate_start) / 60:.2f} min"
)


# ============================================================
# PHASE 3
# CREATE MATCHING_RESULTS.TSV
# ============================================================

print("\n" + "=" * 70)
print("PHASE 3: CREATING matching_results.tsv")
print("=" * 70)

match_start = time.time()

# ------------------------------------------------------------
# Build match groups.
#
# This file is only ~4.6M rows, so unlike the 103M candidate
# file, it is much smaller.
# ------------------------------------------------------------

match_groups = {}

match_pf = pq.ParquetFile(MATCHES_FILE)

processed_matches = 0

for arrow_batch in match_pf.iter_batches(
    batch_size=BATCH_SIZE
):

    cols = arrow_batch.column_names

    # Handle the actual column names safely.
    if "source1_id" in cols:
        s1_col = "source1_id"
    elif "source1_entity_id" in cols:
        s1_col = "source1_entity_id"
    else:
        raise RuntimeError(
            f"Cannot find Source 1 column. "
            f"Columns: {cols}"
        )

    if "candidate_id" in cols:
        cid_col = "candidate_id"
    elif "matched_entity_id" in cols:
        cid_col = "matched_entity_id"
    else:
        raise RuntimeError(
            f"Cannot find candidate column. "
            f"Columns: {cols}"
        )

    source_ids = arrow_batch.column(
        s1_col
    ).to_pylist()

    candidate_ids = arrow_batch.column(
        cid_col
    ).to_pylist()

    for s1, cid in zip(
        source_ids,
        candidate_ids
    ):

        s1 = clean_id(s1)
        cid = clean_id(cid)

        if s1 not in match_groups:
            match_groups[s1] = set()

        match_groups[s1].add(cid)

    processed_matches += len(source_ids)

    if (
        processed_matches % 500_000 < BATCH_SIZE
    ):

        print(
            f"Processed predicted matches: "
            f"{processed_matches:,}"
        )


print(
    f"\nUnique S1 entities with matches: "
    f"{len(match_groups):,}"
)


# ------------------------------------------------------------
# Write EVERY Source 1 entity.
# ------------------------------------------------------------

with open(
    MATCHING_OUTPUT,
    "w",
    encoding="utf-8",
    newline=""
) as f:

    writer = csv.writer(
        f,
        delimiter="\t",
        lineterminator="\n"
    )

    writer.writerow([
        "source1_entity_id",
        "matched_entity_ids"
    ])

    for s1 in source1_ids:

        matches = match_groups.get(
            s1,
            set()
        )

        writer.writerow([
            s1,
            ",".join(sorted(matches))
        ])


print(
    f"\nMatching output created in "
    f"{(time.time() - match_start) / 60:.2f} min"
)


# ============================================================
# CLEANUP
# ============================================================

print("\nCleaning temporary partition files...")

shutil.rmtree(
    WORK_DIR,
    ignore_errors=True
)


# ============================================================
# FINAL CHECKS
# ============================================================

print("\n" + "=" * 70)
print("FINAL OUTPUT CHECK")
print("=" * 70)

for path in [
    CANDIDATE_OUTPUT,
    MATCHING_OUTPUT
]:

    if not os.path.exists(path):
        raise RuntimeError(
            f"Missing output: {path}"
        )

    size_mb = (
        os.path.getsize(path)
        / (1024 * 1024)
    )

    print(
        f"{os.path.basename(path):30s} "
        f"{size_mb:,.1f} MB"
    )


print("\nExpected Source 1 rows:")
print(f"{len(source1_ids):,}")

print("\n" + "=" * 70)
print("FINALIZATION COMPLETE")
print("=" * 70)

print("\nRun the official validator NOW:")
print(
    r"python utils\validate_submission.py "
    r"--matching output\matching_results.tsv "
    r"--candidate output\candidate_pairs.tsv "
    r"--test-dir ..\dataset\test"
)