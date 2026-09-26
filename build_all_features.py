import duckdb
import pandas as pd
import re
from rapidfuzz import fuzz, distance


DB_PATH = "dataset/train/candidate_work.duckdb"
INPUT = "dataset/train/v11_feature_base.parquet"
OUTPUT = "dataset/train/training_features.parquet"

BATCH_SIZE = 100_000


def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def tokenize(value):
    return set(re.findall(r"[a-z0-9]+", clean_text(value)))


def digit_tokens(value):
    return set(re.findall(r"\d+", clean_text(value)))


def calculate_features(df):

    features = []

    for row in df.itertuples(index=False):

        s1_name = clean_text(row.s1_name)
        candidate_name = clean_text(row.candidate_name)

        s1_address = clean_text(row.s1_address)
        candidate_address = clean_text(row.candidate_address)

        # NAME FEATURES
        name_ratio = fuzz.ratio(
            s1_name, candidate_name
        ) / 100.0

        name_wratio = fuzz.WRatio(
            s1_name, candidate_name
        ) / 100.0

        name_token_sort = fuzz.token_sort_ratio(
            s1_name, candidate_name
        ) / 100.0

        name_token_set = fuzz.token_set_ratio(
            s1_name, candidate_name
        ) / 100.0

        name_edit_similarity = (
            1 -
            distance.Levenshtein.distance(
                s1_name,
                candidate_name
            ) /
            max(len(s1_name), len(candidate_name), 1)
        )

        s1_name_tokens = tokenize(s1_name)
        candidate_name_tokens = tokenize(candidate_name)

        if s1_name_tokens or candidate_name_tokens:
            name_token_overlap = (
                len(s1_name_tokens & candidate_name_tokens)
                /
                max(
                    len(s1_name_tokens | candidate_name_tokens),
                    1
                )
            )
        else:
            name_token_overlap = 0.0

        name_length_diff = abs(
            len(s1_name) - len(candidate_name)
        )

        name_token_count_diff = abs(
            len(s1_name_tokens) -
            len(candidate_name_tokens)
        )

        # ADDRESS FEATURES
        address_ratio = fuzz.ratio(
            s1_address,
            candidate_address
        ) / 100.0

        s1_address_tokens = tokenize(s1_address)
        candidate_address_tokens = tokenize(candidate_address)

        if s1_address_tokens or candidate_address_tokens:
            address_token_overlap = (
                len(
                    s1_address_tokens &
                    candidate_address_tokens
                )
                /
                max(
                    len(
                        s1_address_tokens |
                        candidate_address_tokens
                    ),
                    1
                )
            )
        else:
            address_token_overlap = 0.0

        s1_digits = digit_tokens(s1_address)
        candidate_digits = digit_tokens(candidate_address)

        if s1_digits or candidate_digits:
            address_digit_overlap = (
                len(s1_digits & candidate_digits)
                /
                max(
                    len(s1_digits | candidate_digits),
                    1
                )
            )
        else:
            address_digit_overlap = 0.0

        address_length_diff = abs(
            len(s1_address) -
            len(candidate_address)
        )

        address_token_count_diff = abs(
            len(s1_address_tokens) -
            len(candidate_address_tokens)
        )

        # COUNTRY
        country_match = int(
            clean_text(row.s1_country)
            ==
            clean_text(row.candidate_country)
        )

        # SOURCE
        source_indicator = (
            2 if row.source == "S2" else 3
        )

        features.append([
            name_ratio,
            name_wratio,
            name_token_sort,
            name_token_set,
            name_edit_similarity,
            name_token_overlap,
            name_length_diff,
            name_token_count_diff,
            address_ratio,
            address_token_overlap,
            address_digit_overlap,
            address_length_diff,
            address_token_count_diff,
            country_match,
            source_indicator
        ])

    columns = [
        "name_ratio",
        "name_wratio",
        "name_token_sort",
        "name_token_set",
        "name_edit_similarity",
        "name_token_overlap",
        "name_length_diff",
        "name_token_count_diff",
        "address_ratio",
        "address_token_overlap",
        "address_digit_overlap",
        "address_length_diff",
        "address_token_count_diff",
        "country_match",
        "source_indicator"
    ]

    return pd.DataFrame(
        features,
        columns=columns
    )


print("Connecting to DuckDB...")

con = duckdb.connect(DB_PATH)

print("Counting total rows...")

total_rows = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{INPUT}')
""").fetchone()[0]

print("Total rows:", total_rows)
print()

# Start fresh
con.execute(f"""
    COPY (
        SELECT
            CAST(NULL AS VARCHAR) AS source1_id,
            CAST(NULL AS VARCHAR) AS candidate_id,
            CAST(NULL AS VARCHAR) AS source,
            CAST(NULL AS DOUBLE) AS name_ratio,
            CAST(NULL AS DOUBLE) AS name_wratio,
            CAST(NULL AS DOUBLE) AS name_token_sort,
            CAST(NULL AS DOUBLE) AS name_token_set,
            CAST(NULL AS DOUBLE) AS name_edit_similarity,
            CAST(NULL AS DOUBLE) AS name_token_overlap,
            CAST(NULL AS DOUBLE) AS name_length_diff,
            CAST(NULL AS DOUBLE) AS name_token_count_diff,
            CAST(NULL AS DOUBLE) AS address_ratio,
            CAST(NULL AS DOUBLE) AS address_token_overlap,
            CAST(NULL AS DOUBLE) AS address_digit_overlap,
            CAST(NULL AS DOUBLE) AS address_length_diff,
            CAST(NULL AS DOUBLE) AS address_token_count_diff,
            CAST(NULL AS DOUBLE) AS country_match,
            CAST(NULL AS DOUBLE) AS source_indicator
        WHERE FALSE
    )
    TO '{OUTPUT}'
    (FORMAT PARQUET);
""")

processed = 0

while processed < total_rows:

    print(
        f"Processing rows "
        f"{processed:,} -> "
        f"{min(processed + BATCH_SIZE, total_rows):,}"
    )

    df = con.execute(f"""
        SELECT *
        FROM read_parquet('{INPUT}')
        LIMIT {BATCH_SIZE}
        OFFSET {processed}
    """).fetchdf()

    if len(df) == 0:
        break

    feature_df = calculate_features(df)

    result = pd.concat(
        [
            df[
                [
                    "source1_id",
                    "candidate_id",
                    "source"
                ]
            ].reset_index(drop=True),

            feature_df.reset_index(drop=True)
        ],
        axis=1
    )

    # Save each batch separately first
    batch_file = (
        f"dataset/train/"
        f"feature_batch_{processed}.parquet"
    )

    result.to_parquet(
        batch_file,
        index=False
    )

    processed += len(df)

    print(
        f"Completed: "
        f"{processed:,} / {total_rows:,}"
    )

print()
print("Combining feature batches...")

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet(
            'dataset/train/feature_batch_*.parquet'
        )
    )
    TO '{OUTPUT}'
    (FORMAT PARQUET);
""")

final_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{OUTPUT}')
""").fetchone()[0]

print()
print("===================================")
print("FEATURE GENERATION COMPLETE!")
print("===================================")
print("Rows:", final_count)
print("Expected:", total_rows)
print("Output:", OUTPUT)
print("===================================")

con.close()