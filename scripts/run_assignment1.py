import argparse
import json
from pathlib import Path

from src.data import load_image_dataset
from src.eval_bovw import DEFAULT_VOCAB_SIZES, evaluate_bovw_vocab_sizes


def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment 1: Dense SIFT BoVW + Linear SVM")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to extracted pizza_steak_sushi directory (containing train/ and test/)",
    )
    parser.add_argument(
        "--vocab-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_VOCAB_SIZES,
        help="List of visual word counts (default: 10 50 100 200 400)",
    )
    parser.add_argument("--c", type=float, default=1.0, help="LinearSVC regularization C")
    parser.add_argument("--output", type=str, default="results_assignment1_bovw.json")
    args = parser.parse_args()

    train_paths, test_paths, train_labels, test_labels, label_names = load_image_dataset(args.data_dir)
    results = evaluate_bovw_vocab_sizes(
        train_paths=train_paths,
        test_paths=test_paths,
        train_labels=train_labels,
        test_labels=test_labels,
        vocab_sizes=args.vocab_sizes,
        c_value=args.c,
    )

    print("\n=== Assignment 1 Summary (Dense SIFT BoVW + Linear SVM) ===")
    print(f"Classes ({len(label_names)}): {label_names}")
    for row in results:
        print(
            f"Visual Words = {row['vocab_size']:3d} | "
            f"Accuracy = {row['accuracy']:.4f} | Macro-F1 = {row['macro_f1']:.4f}"
        )

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Saved detailed results to {args.output}")


if __name__ == "__main__":
    main()