from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm

from src.cnn_encodings import IMAGENET_1K_21K_MODELS, PretrainedCNNEncoder


def evaluate_pretrained_cnn_models(
    train_paths: List[str],
    test_paths: List[str],
    train_labels: List[int],
    test_labels: List[int],
    model_names: Optional[List[str]] = None,
    c_value: float = 1.0,
    batch_size: int = 32,
    random_state: int = 42,
) -> List[Dict]:
    models_to_eval = model_names if model_names is not None else IMAGENET_1K_21K_MODELS
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)
    results: List[Dict] = []

    for model_name in tqdm(models_to_eval, desc="Evaluating Pre-trained 1K/21K Models"):
        encoder = PretrainedCNNEncoder(model_name=model_name, batch_size=batch_size)
        X_train = encoder.encode(train_paths)
        X_test = encoder.encode(test_paths)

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
                "model_name": model_name,
                "feature_dim": int(X_train.shape[1]),
                "accuracy": acc,
                "macro_f1": macro_f1,
                "report": report,
            }
        )

    return results