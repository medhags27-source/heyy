import polars as pl

# Load ground truth
ground_truth = pl.read_csv(
    "dataset/train/train_ground_truth.tsv",
    separator="\t"
)

# Convert ground truth into one row per true match
positive_pairs = (
    ground_truth
    .filter(
        pl.col("matched_entity_ids").is_not_null()
        & (pl.col("matched_entity_ids") != "")
    )
    .with_columns(
        pl.col("matched_entity_ids")
        .str.split(",")
        .alias("matched_ids")
    )
    .explode("matched_ids")
    .rename({
        "source1_entity_id": "source1_id",
        "matched_ids": "matched_id"
    })
    .select([
        "source1_id",
        "matched_id"
    ])
    .with_columns(
        pl.lit(1).alias("label")
    )
)

print("Positive training pairs:", positive_pairs.height)

print("\nFirst 10 positive pairs:")
print(positive_pairs.head(10))