from typing import List, Optional
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans


class DenseSIFTBoVW:
    def __init__(
        self,
        vocab_size: int = 100,
        step_size: int = 8,
        scales: Optional[List[int]] = None,
        max_train_descriptors: int = 200_000,
        random_state: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.step_size = step_size
        self.scales = scales if scales is not None else [4, 8, 12]
        self.max_train_descriptors = max_train_descriptors
        self.random_state = random_state
        self.sift = cv2.SIFT_create()
        self.kmeans: Optional[MiniBatchKMeans] = None

    def extract_dense_descriptors(self, image_path: str) -> np.ndarray:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to read image: {image_path}")

        h, w = gray.shape
        all_descriptors: List[np.ndarray] = []

        for scale in self.scales:
            keypoints = [
                cv2.KeyPoint(float(x), float(y), float(scale))
                for y in range(self.step_size // 2, h, self.step_size)
                for x in range(self.step_size // 2, w, self.step_size)
            ]
            if not keypoints:
                continue
            _, descriptors = self.sift.compute(gray, keypoints)
            if descriptors is not None and len(descriptors) > 0:
                all_descriptors.append(descriptors.astype(np.float32))

        if not all_descriptors:
            return np.zeros((0, 128), dtype=np.float32)

        return np.vstack(all_descriptors)

    def fit_vocabulary(self, train_image_paths: List[str]) -> "DenseSIFTBoVW":
        rng = np.random.default_rng(self.random_state)
        sampled_chunks: List[np.ndarray] = []
        total_collected = 0

        for path in train_image_paths:
            desc = self.extract_dense_descriptors(path)
            if len(desc) == 0:
                continue
            if total_collected + len(desc) > self.max_train_descriptors:
                needed = max(1, self.max_train_descriptors - total_collected)
                idx = rng.choice(len(desc), size=min(needed, len(desc)), replace=False)
                sampled_chunks.append(desc[idx])
                total_collected += len(idx)
                break
            sampled_chunks.append(desc)
            total_collected += len(desc)

        if not sampled_chunks:
            raise RuntimeError("No SIFT descriptors could be extracted from training images.")

        corpus = np.vstack(sampled_chunks)
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            random_state=self.random_state,
            batch_size=4096,
            n_init="auto",
        )
        self.kmeans.fit(corpus)
        return self

    def encode_image(self, image_path: str) -> np.ndarray:
        if self.kmeans is None:
            raise RuntimeError("Vocabulary has not been fitted. Call fit_vocabulary first.")

        desc = self.extract_dense_descriptors(image_path)
        hist = np.zeros(self.vocab_size, dtype=np.float32)
        if len(desc) == 0:
            return hist

        words = self.kmeans.predict(desc)
        counts = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
        norm = np.linalg.norm(counts)
        if norm > 0:
            counts /= norm
        return counts

    def transform(self, image_paths: List[str]) -> np.ndarray:
        return np.vstack([self.encode_image(p) for p in image_paths])