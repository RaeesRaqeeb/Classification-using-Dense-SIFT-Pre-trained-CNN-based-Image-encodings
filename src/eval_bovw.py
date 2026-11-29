from typing import Dict, List
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm

from src.dense_sift_bovw import DenseSIFTBoVW

DEFAULT_VOCAB_SIZES = [10, 50, 100, 200, 400]


def evaluate_bovw_vocab_sizes(
    train_paths: List[str],
    test_paths: List[str],
    train_labels: List[int],
    test_labels: List[int],
    vocab_sizes: List[int] = DEFAULT_VOCAB_SIZES,
    c_value: float = 1.0,
    random_state: int = 42,
) -> List[Dict]:
    results: List[Dict] = []
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    for k in tqdm(vocab_sizes, desc="Evaluating Visual Word Counts"):
        bovw = DenseSIFTBoVW(vocab_size=k, random_state=random_state)
        bovw.fit_vocabulary(train_paths)

        X_train = bovw.transform(train_paths)
        X_test = bovw.transform(test_paths)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LinearSVC(C=c_value, random_state=random_state, max_iter=5000)
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)

        results.append(
            {
                "vocab_size": k,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "report": report,
            }
        )

    return results