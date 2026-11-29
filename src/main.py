

from pathlib import Path

import positional_index
import term_statistics
import tf_idf
import queries
import ranking


def run_stage(title, module_main):
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)
    module_main()


def interactive(index, idf, normalized):
    print(
        "\nInteractive mode. Type a phrase, 'A AND B', "
        "or 'A AND NOT B' ('exit' to quit)."
    )

    while True:
        q = input("query> ").strip()

        if q.lower() in ("exit", "quit", ""):
            break

        res, kind = ranking.run_query(index, idf, normalized, q)
        ranking.display(res, kind)


if __name__ == "__main__":

    # Select dataset folder
    default_dataset = "dataset"

    print("\n" + "=" * 60)
    print("DATASET SELECTION")
    print("=" * 60)
    print(f"Default dataset: {default_dataset}")

    dataset_input = input(
        "Enter dataset folder (press Enter for default): "
    ).strip()

    dataset_dir = dataset_input if dataset_input else default_dataset

    print(f"\nSelected dataset: {dataset_dir}")

    # 1) Positional Index
    run_stage(
        "1) POSITIONAL INDEX (PySpark)",
        lambda: positional_index.main(dataset_dir)
    )

    # 2) TF / DF / IDF
    def run_term_statistics():
        idx = term_statistics.load_index()

        results = term_statistics.compute_term_statistics(idx)

        term_statistics.display_results(
            results[0],
            results[1],
            results[3],
            results[4]
        )

        term_statistics.save_results(*results)

    run_stage("2) TF / DF / IDF", run_term_statistics)

    # 3) TF-IDF
    run_stage("3) TF-IDF & NORMALIZATION", tf_idf.main)

    # 4) Queries
    run_stage("4) PHRASE & BOOLEAN QUERIES", queries.main)

    # 5) Ranking
    run_stage("5) SIMILARITY & RANKING", ranking.main)

    # Interactive mode
    idx = queries.load_index()
    idf, normalized = ranking.build_model(idx)

    interactive(idx, idf, normalized)
