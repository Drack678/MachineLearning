"""Classical (W1-style) perception: TF-IDF + SVD representation and a character n-gram LM.

They replace the deep W2/W4 features in the ``no_deep`` ablation and power the heuristic
baseline agents. Everything is fitted on TRAIN sentences only.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

_WORD = re.compile(r"[a-z]+")


class ClassicalEncoder:
    """Character 2-4 gram TF-IDF compressed with truncated SVD (LSA)."""

    def __init__(self, dim: int, seed: int) -> None:
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                      max_features=60_000, sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=dim, random_state=seed)),
        ])

    def fit(self, texts: list[str]) -> ClassicalEncoder:
        self.pipe.fit(texts)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.pipe.transform(texts).astype(np.float32)


class SpecialtyClassifier:
    """Sentence -> P(specialty) over the seen specialties (W6 specialty task, W1 TF-IDF model).

    ``cross_fit_predict`` gives out-of-fold probabilities for TRAIN entries (folds grouped by
    document), so the agents never train on in-sample, over-confident probabilities that the
    held-out banks would not have.
    """

    def __init__(self, classes: tuple[str, ...], seed: int) -> None:
        self.classes = list(classes)
        self.seed = seed
        self.model = self._new()

    def _new(self) -> Pipeline:
        from sklearn.linear_model import LogisticRegression

        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=80_000)),
            ("lr", LogisticRegression(C=4.0, max_iter=2000, random_state=self.seed)),
        ])

    def _proba(self, model: Pipeline, texts: list[str]) -> np.ndarray:
        p = model.predict_proba(texts)
        out = np.zeros((len(texts), len(self.classes)), dtype=np.float32)
        for j, c in enumerate(model.classes_):
            out[:, self.classes.index(c)] = p[:, j]
        return out

    def fit(self, texts: list[str], labels: list[str]) -> SpecialtyClassifier:
        self.model.fit(texts, labels)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._proba(self.model, texts)

    def cross_fit_predict(self, fit_texts: list[str], fit_labels: list[str], fit_groups: np.ndarray,
                          pred_texts: list[str], pred_groups: np.ndarray, n_folds: int = 5) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        groups = np.unique(fit_groups)
        fold_of = dict(zip(rng.permutation(groups), np.arange(len(groups)) % n_folds, strict=True))
        fit_fold = np.array([fold_of[g] for g in fit_groups])
        pred_fold = np.array([fold_of.get(g, -1) for g in pred_groups])
        out = np.zeros((len(pred_texts), len(self.classes)), dtype=np.float32)
        fit_texts_arr, fit_labels_arr = np.asarray(fit_texts, dtype=object), np.asarray(fit_labels, dtype=object)
        pred_texts_arr = np.asarray(pred_texts, dtype=object)
        for f in range(n_folds):
            model = self._new().fit(list(fit_texts_arr[fit_fold != f]), list(fit_labels_arr[fit_fold != f]))
            sel = pred_fold == f
            if sel.any():
                out[sel] = self._proba(model, list(pred_texts_arr[sel]))
        if (pred_fold == -1).any():
            out[pred_fold == -1] = self.predict_proba(list(pred_texts_arr[pred_fold == -1]))
        return out


class CharNGramLM:
    """Interpolated character trigram LM (the W1 n-gram lookup idea) + word OOV rate."""

    def __init__(self, lambdas: tuple[float, float, float] = (0.6, 0.3, 0.1)) -> None:
        self.l3, self.l2, self.l1 = lambdas
        self.c1: Counter = Counter()
        self.c2: Counter = Counter()
        self.c3: Counter = Counter()
        self.ctx1: Counter = Counter()
        self.ctx2: Counter = Counter()
        self.total = 0
        self.vocab_size = 1
        self.words: set[str] = set()

    def fit(self, texts: list[str]) -> CharNGramLM:
        word_counts: Counter = Counter()
        for t in texts:
            s = "  " + t
            for i in range(2, len(s)):
                a, b, c = s[i - 2], s[i - 1], s[i]
                self.c1[c] += 1
                self.c2[(b, c)] += 1
                self.c3[(a, b, c)] += 1
                self.ctx1[b] += 1
                self.ctx2[(a, b)] += 1
            word_counts.update(_WORD.findall(t.lower()))
        self.total = sum(self.c1.values())
        self.vocab_size = len(self.c1) + 1
        self.words = {w for w, n in word_counts.items() if n >= 2}
        return self

    def _prob(self, a: str, b: str, c: str) -> float:
        p1 = (self.c1[c] + 1) / (self.total + self.vocab_size)
        p2 = self.c2[(b, c)] / self.ctx1[b] if self.ctx1[b] else 0.0
        p3 = self.c3[(a, b, c)] / self.ctx2[(a, b)] if self.ctx2[(a, b)] else 0.0
        return self.l3 * p3 + self.l2 * p2 + self.l1 * p1

    def features(self, texts: list[str]) -> np.ndarray:
        """[mean NLL per char (nats), word OOV rate] for each text."""
        out = np.zeros((len(texts), 2), dtype=np.float32)
        for i, t in enumerate(texts):
            s = "  " + t
            nll = [-math.log(self._prob(s[j - 2], s[j - 1], s[j])) for j in range(2, len(s))]
            words = _WORD.findall(t.lower())
            oov = sum(w not in self.words for w in words) / max(1, len(words))
            out[i] = (float(np.mean(nll)) if nll else 0.0, oov)
        return out
