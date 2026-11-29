import os
import re
import sys
import json
from pathlib import Path
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Spark workers must be able to import this folder (needed when run through main.py)
_SRC = str(Path(__file__).resolve().parent)
os.environ["PYTHONPATH"] = _SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common import natural_key, DOCS_FILE

DATASET_DIR = PROJECT_DIR / "dataset"

OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_FILE = OUTPUT_DIR / "positional_index.json"


# ==========================================
# 2. Tokenization Function
# ==========================================

def tokenize(text):
    """
    Convert text into lowercase tokens.
    """

    tokens = re.findall(r"[a-z0-9]+", text.lower())

    return tokens


# ==========================================
# 3. Build Positional Index
# ==========================================


def build_positional_index(spark, dataset_dir=None):

    sc = spark.sparkContext

    # Select dataset folder
    selected_dataset = Path(dataset_dir) if dataset_dir else DATASET_DIR

    if not selected_dataset.is_absolute():
        selected_dataset = PROJECT_DIR / selected_dataset

    files = sorted(
        selected_dataset.glob("*.txt"),
        key=lambda file: natural_key(file.name)
    )

    if not files:
        raise FileNotFoundError(
            f"No .txt files found in: {selected_dataset}"
        )

    # Read documents
    local_documents = [
        (str(file), file.read_text(encoding="utf-8"))
        for file in files
    ]

    # Distribute documents using Spark RDD
    documents = sc.parallelize(
        local_documents,
        min(len(local_documents), sc.defaultParallelism)
    )

    print(f"Loaded {len(local_documents)} documents.")
    print(f"Dataset folder: {selected_dataset}")

    # Extract document IDs
    doc_ids = sorted(
        documents.map(
            lambda d: os.path.splitext(os.path.basename(d[0]))[0]
        ).collect(),
        key=natural_key
    )

    # Generate (term, document ID, position)
    term_positions = documents.flatMap(
        lambda document: [
            (
                (
                    term,
                    os.path.splitext(os.path.basename(document[0]))[0]
                ),
                position
            )
            for position, term in enumerate(
                tokenize(document[1]), start=1
            )
        ]
    )

    # Group positions by term and document
    grouped_positions = term_positions.groupByKey()

    term_document_positions = grouped_positions.map(
        lambda item: (
            item[0][0],
            (item[0][1], sorted(list(item[1])))
        )
    )

    # Group documents under each term
    positional_index_rdd = term_document_positions.groupByKey()

    positional_index = {}

    for term, document_positions in positional_index_rdd.collect():

        positional_index[term] = {
            doc_id: positions
            for doc_id, positions in sorted(
                document_positions,
                key=lambda item: natural_key(item[0])
            )
        }

    # Save current document IDs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)

    return dict(sorted(positional_index.items()))

# ==========================================
# 4. Display Positional Index
# ==========================================

def display_positional_index(positional_index):

    print("\n========== POSITIONAL INDEX ==========\n")

    for term, documents in positional_index.items():

        print(term)

        for doc_id, positions in documents.items():

            print(f"    {doc_id}: {positions}")

        print()


# ==========================================
# 5. Save Positional Index as JSON
# ==========================================

def save_positional_index(positional_index):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            positional_index,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nPositional Index saved to: {OUTPUT_FILE}")


# ==========================================
# 6. Main Function
# ==========================================

def main(dataset_dir=None):

    spark = (
        SparkSession.builder
        .appName("Education_Positional_Index")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        print("Starting Positional Index Construction...")

        positional_index = build_positional_index(spark, dataset_dir)

        display_positional_index(positional_index)

        save_positional_index(positional_index)

        print("\nPositional Index Built Successfully!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
