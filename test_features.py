import duckdb
import re
import numpy as np
import pandas as pd

from rapidfuzz.fuzz import (
    ratio,
    WRatio,
    token_sort_ratio,
    token_set_ratio
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DB_PATH = "dataset/train/candidate_work.duckdb"

con = duckdb.connect(DB_PATH)


# ============================================================
# 1. GET 100 V11 CANDIDATE PAIRS
# ============================================================

pairs = con.execute("""
    SELECT source1_id, candidate_id
    FROM v11_candidates
    LIMIT 10000
""").fetchdf()

print("Candidate pairs:", len(pairs))


# ============================================================
# 2. LOAD SOURCE RECORDS
# ============================================================

s1 = con.execute("""
    SELECT
        entity_id,
        name_normalized,
        business_address,
        country
    FROM s1
""").fetchdf()

s2 = con.execute("""
    SELECT
        entity_id,
        name_normalized,
        business_address,
        country
    FROM s2
""").fetchdf()

s3 = con.execute("""
    SELECT
        entity_id,
        name_normalized,
        business_address,
        country
    FROM s3
""").fetchdf()


s1 = s1.set_index("entity_id")
s2 = s2.set_index("entity_id")
s3 = s3.set_index("entity_id")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def clean(x):
    if pd.isna(x):
        return ""
    return str(x).lower().strip()


def tokens(x):
    return set(re.findall(r"[a-z0-9]+", clean(x)))


def token_overlap(a, b):
    ta = tokens(a)
    tb = tokens(b)

    if not ta or not tb:
        return 0.0

    return len(ta & tb) / len(ta | tb)


def digit_tokens(x):
    return set(re.findall(r"\d+", clean(x)))


def digit_overlap(a, b):
    da = digit_tokens(a)
    db = digit_tokens(b)

    if not da or not db:
        return 0.0

    return len(da & db) / len(da | db)


def edit_similarity(a, b):
    a = clean(a)
    b = clean(b)

    if not a and not b:
        return 1.0

    if not a or not b:
        return 0.0

    # normalized Levenshtein-style similarity
    from rapidfuzz.distance import Levenshtein
    distance = Levenshtein.distance(a, b)

    return 1.0 - (
        distance / max(len(a), len(b))
    )


# ============================================================
# 4. BUILD TEXT FOR TF-IDF
# ============================================================

name_texts = []

for _, row in pairs.iterrows():

    s1_row = s1.loc[row["source1_id"]]

    if str(row["candidate_id"]).startswith("S2-"):
        cand = s2.loc[row["candidate_id"]]
    else:
        cand = s3.loc[row["candidate_id"]]

    name_texts.append(
        clean(s1_row["name_normalized"])
    )

    name_texts.append(
        clean(cand["name_normalized"])
    )


# Word TF-IDF
word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

word_matrix = word_vectorizer.fit_transform(name_texts)


# Character TF-IDF
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 4),
    min_df=1
)

char_matrix = char_vectorizer.fit_transform(name_texts)


# ============================================================
# 5. GENERATE 15 FEATURES
# ============================================================

features = []
labels = []


for i, (_, row) in enumerate(pairs.iterrows()):

    s1_row = s1.loc[row["source1_id"]]

    candidate_id = row["candidate_id"]

    if str(candidate_id).startswith("S2-"):
        cand = s2.loc[candidate_id]
        source_indicator = 0
    else:
        cand = s3.loc[candidate_id]
        source_indicator = 1

    name1 = clean(s1_row["name_normalized"])
    name2 = clean(cand["name_normalized"])

    addr1 = clean(s1_row["business_address"])
    addr2 = clean(cand["business_address"])

    country1 = clean(s1_row["country"])
    country2 = clean(cand["country"])


    # --------------------------------------------------------
    # NAME FEATURES
    # --------------------------------------------------------

    name_ratio = ratio(name1, name2) / 100.0

    name_wratio = WRatio(name1, name2) / 100.0

    name_token_sort = token_sort_ratio(
        name1, name2
    ) / 100.0

    name_token_set = token_set_ratio(
        name1, name2
    ) / 100.0

    name_edit = edit_similarity(
        name1, name2
    )

    name_overlap = token_overlap(
        name1, name2
    )

    name_length_diff = abs(
        len(name1) - len(name2)
    )


    # --------------------------------------------------------
    # ADDRESS FEATURES
    # --------------------------------------------------------

    address_ratio = ratio(
        addr1, addr2
    ) / 100.0

    address_overlap = token_overlap(
        addr1, addr2
    )

    address_digit_overlap = digit_overlap(
        addr1, addr2
    )

    address_length_diff = abs(
        len(addr1) - len(addr2)
    )


    # --------------------------------------------------------
    # COUNTRY
    # --------------------------------------------------------

    country_match = int(
        country1 == country2
        and country1 != ""
    )


    # --------------------------------------------------------
    # TF-IDF NAME FEATURES
    # --------------------------------------------------------

    s1_idx = 2 * i
    cand_idx = 2 * i + 1

    word_cosine = cosine_similarity(
        word_matrix[s1_idx],
        word_matrix[cand_idx]
    )[0][0]

    char_cosine = cosine_similarity(
        char_matrix[s1_idx],
        char_matrix[cand_idx]
    )[0][0]


    # --------------------------------------------------------
    # SOURCE INDICATOR
    # --------------------------------------------------------

    # 0 = S2
    # 1 = S3


    # --------------------------------------------------------
    # 15 FEATURES
    # --------------------------------------------------------

    features.append([
        name_ratio,              # 1
        name_wratio,             # 2
        name_token_sort,         # 3
        name_token_set,          # 4
        name_edit,               # 5
        name_overlap,            # 6
        name_length_diff,        # 7
        address_ratio,           # 8
        address_overlap,         # 9
        address_digit_overlap,   # 10
        address_length_diff,     # 11
        country_match,           # 12
        word_cosine,             # 13
        char_cosine,             # 14
        source_indicator         # 15
    ])


# ============================================================
# 6. FEATURE DATAFRAME
# ============================================================

feature_names = [
    "name_ratio",
    "name_wratio",
    "name_token_sort",
    "name_token_set",
    "name_edit_similarity",
    "name_token_overlap",
    "name_length_diff",
    "address_ratio",
    "address_token_overlap",
    "address_digit_overlap",
    "address_length_diff",
    "country_match",
    "name_word_tfidf_cosine",
    "name_char_tfidf_cosine",
    "source_indicator"
]


feature_df = pd.DataFrame(
    features,
    columns=feature_names
)


# ============================================================
# 7. ADD IDS
# ============================================================

feature_df.insert(
    0,
    "candidate_id",
    pairs["candidate_id"].values
)

feature_df.insert(
    0,
    "source1_id",
    pairs["source1_id"].values
)


# ============================================================
# 8. CREATE LABELS
# ============================================================

ground_truth = con.execute("""
    SELECT
        source1_entity_id,
        matched_entity_ids
    FROM ground_truth
    WHERE matched_entity_ids IS NOT NULL
      AND matched_entity_ids <> ''
""").fetchdf()


positive_pairs = set()

for _, row in ground_truth.iterrows():

    s1_id = row["source1_entity_id"]

    for candidate_id in str(
        row["matched_entity_ids"]
    ).split(","):

        positive_pairs.add(
            (s1_id, candidate_id)
        )


feature_df["label"] = [
    int(
        (s1_id, candidate_id)
        in positive_pairs
    )
    for s1_id, candidate_id
    in zip(
        feature_df["source1_id"],
        feature_df["candidate_id"]
    )
]


# ============================================================
# 9. RESULTS
# ============================================================

print("\n====================================")
print("FEATURE PIPELINE TEST")
print("====================================")

print("Candidate pairs:", len(feature_df))

print(
    "Feature columns:",
    len(feature_names)
)

print(
    "Positive labels:",
    int(feature_df["label"].sum())
)

print(
    "Negative labels:",
    int((feature_df["label"] == 0).sum())
)

print("\nFeature names:")

for i, name in enumerate(
    feature_names,
    start=1
):
    print(i, name)


print("\nFeature preview:")
print(
    feature_df.head()
)


con.close()