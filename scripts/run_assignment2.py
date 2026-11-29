import argparse
import json
from pathlib import Path

from src.cnn_encodings import IMAGENET_1K_21K_MODELS
from src.data import load_image_dataset
from src.eval_cnn import evaluate_pretrained_cnn_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment 2: Pre-trained 1K/21K Encodings + Linear SVM")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset directory containing train/ and test/",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=IMAGENET_1K_21K_MODELS,
        help="5 Hugging Face model IDs containing '1K' or '21K'",
    )
    parser.add_argument("--c", type=float, default=1.0, help="LinearSVC regularization C")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default="results_assignment2_cnn.json")
    args = parser.parse_args()

    train_paths, test_paths, train_labels, test_labels, label_names = load_image_dataset(args.data_dir)
    results = evaluate_pretrained_cnn_models(
        train_paths=train_paths,
        test_paths=test_paths,
        train_labels=train_labels,
        test_labels=test_labels,
        model_names=args.models,
        c_value=args.c,
        batch_size=args.batch_size,
    )

    print("\n=== Assignment 2 Summary (Pre-trained 1K/21K Encodings + Linear SVM) ===")
    print(f"Classes ({len(label_names)}): {label_names}")
    for row in results:
        print(
            f"{row['model_name']} | dim={row['feature_dim']} | "
            f"Accuracy = {row['accuracy']:.4f} | Macro-F1 = {row['macro_f1']:.4f}"
        )

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Saved detailed results to {args.output}")


if __name__ == "__main__":
    main()