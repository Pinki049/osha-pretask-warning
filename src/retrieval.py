import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from schema import clean_text

STOPWORDS = set("""a an the and or of to in on at by for with from as is was were be been being it its this that these those
he she they his her their him them who which while when during after before then than into onto over under up down out
employee employees worker workers approximately approx a.m. p.m. am pm""".split())

SYNONYMS = {
    "shuttering": "formwork",
    "scaffolding": "scaffold",
    "scaffolds": "scaffold",
    "metre": "meter",
    "metres": "meter",
    "meters": "meter",
    "storey": "story",
    "storeys": "story",
    "stories": "story",
    "lorry": "truck",
    "dumper": "dump",
    "trackhoe": "excavator",
    "backhoe": "excavator",
    "feet": "ft",
    "foot": "ft",
}


def stem(token):
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", clean_text(text).lower())
    out = []
    for tok in tokens:
        tok = SYNONYMS.get(tok, tok)
        if tok in STOPWORDS or len(tok) < 2 or tok.isdigit():
            continue
        out.append(stem(tok))
    return out


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = docs_tokens
        self.doc_len = np.array([len(d) for d in docs_tokens], dtype=float)
        self.avg_len = self.doc_len.mean()
        self.tf = [Counter(d) for d in docs_tokens]
        df = Counter()
        for d in docs_tokens:
            df.update(set(d))
        n = len(docs_tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens):
        out = np.zeros(len(self.docs))
        for t in set(query_tokens):
            if t not in self.idf:
                continue
            idf = self.idf[t]
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


def ranks_from_scores(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class Retriever:
    DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, corpus, cache_dir="data/processed", use_dense=True):
        self.corpus = corpus.reset_index(drop=True)
        self.texts = [clean_text(t) for t in self.corpus["abstract"]]
        self.tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25(self.tokens)
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                     ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.tfidf_matrix = self.tfidf.fit_transform(self.texts)
        self.dense_model = None
        self.dense_matrix = None
        self.dense_error = None
        if use_dense:
            self._load_dense(Path(cache_dir))

    def _load_dense(self, cache_dir):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            self.dense_error = f"sentence-transformers not available ({type(exc).__name__})"
            return
        try:
            self.dense_model = SentenceTransformer(self.DENSE_MODEL)
            cache = cache_dir / "dense_embeddings.npz"
            ids = self.corpus["record_id"].to_numpy()
            if cache.exists():
                saved = np.load(cache)
                if np.array_equal(saved["ids"], ids):
                    self.dense_matrix = saved["emb"]
                    return
            emb = self.dense_model.encode(self.texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
            self.dense_matrix = np.asarray(emb)
            np.savez(cache, ids=ids, emb=self.dense_matrix)
        except Exception as exc:
            self.dense_model = None
            self.dense_matrix = None
            self.dense_error = f"could not load dense model ({type(exc).__name__}: {exc})"

    @property
    def has_dense(self):
        return self.dense_matrix is not None

    def available_modes(self):
        modes = ["bm25", "tfidf"]
        if self.has_dense:
            modes.append("dense")
        modes.append("hybrid")
        return modes

    def score_all(self, query, mode):
        if mode == "bm25":
            return self.bm25.scores(tokenize(query))
        if mode == "tfidf":
            return self.tfidf_cosine(query)
        if mode == "dense":
            if not self.has_dense:
                raise ValueError("dense mode is not available: " + str(self.dense_error))
            q = self.dense_model.encode([query], normalize_embeddings=True)[0]
            return self.dense_matrix @ q
        if mode == "hybrid":
            parts = ["bm25", "dense"] if self.has_dense else ["bm25", "tfidf"]
            fused = np.zeros(len(self.texts))
            for part in parts:
                fused += 1.0 / (60 + ranks_from_scores(self.score_all(query, part)))
            return fused
        raise ValueError(f"unknown mode: {mode}")

    def dense_top_score(self, query):
        if not self.has_dense:
            return None
        q = self.dense_model.encode([query], normalize_embeddings=True)[0]
        return float((self.dense_matrix @ q).max())

    def bm25_top_score(self, query):
        return float(self.bm25.scores(tokenize(query)).max())

    def tfidf_cosine(self, query):
        q = self.tfidf.transform([query])
        return (self.tfidf_matrix @ q.T).toarray().ravel()

    def search(self, query, mode="hybrid", k=3):
        scores = self.score_all(query, mode)
        order = np.argsort(-scores, kind="stable")[:k]
        sim = self.tfidf_cosine(query)
        hits = []
        for rank, idx in enumerate(order, start=1):
            row = self.corpus.iloc[idx]
            hits.append({
                "rank": rank,
                "record_id": int(row["record_id"]),
                "score": float(scores[idx]),
                "lexical_similarity": float(sim[idx]),
                "index": int(idx),
            })
        return hits