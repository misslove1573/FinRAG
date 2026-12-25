"""进程内只保存一份语料、名称表、向量和编码器。不缓存答案。"""

import hashlib
import json
import math
from array import array
from collections import Counter
from functools import cached_property, lru_cache

import retrieval as r
from company_names import directory


def stamp(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns, st.st_ino


@lru_cache(maxsize=1)
def _names(path, version):
    return directory(path)


def names_for(root):
    path = root / "company_names.csv"
    return _names(path, stamp(path) if path.exists() else None)


class Corpus:
    def __init__(self, path):
        self.rows = list(r.chunks(path))

    @cached_property
    def key(self):
        raw = r.MODEL + json.dumps(self.rows, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    @cached_property
    def index(self):
        # 紧凑数组交替存放片段编号和词频，避免为每个命中分配元组。
        postings, lengths = {}, []
        for i, d in enumerate(self.rows):
            counts = Counter(r.terms(d["field"] + " " + d["text"]))
            lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                if term not in postings:
                    postings[term] = array("I")
                postings[term].extend((i, freq))
        avg = sum(lengths) / max(1, len(lengths)) or 1
        return postings, [1 - 0.75 + 0.75 * x / avg for x in lengths]

    def rank(self, query, depth=50):
        postings, norm = self.index
        scores = Counter()
        for term in dict.fromkeys(r.terms(query)):
            hits = postings.get(term, ())
            n = len(hits) // 2
            idf = math.log1p((len(self.rows) - n + 0.5) / (n + 0.5))
            for j in range(0, len(hits), 2):
                i, f = hits[j], hits[j + 1]
                scores[i] += idf * f * 2.5 / (f + 1.5 * norm[i])
        return [i for i, _ in scores.most_common(depth)]


@lru_cache(maxsize=1)
def _corpus(path, version):
    return Corpus(path)


def corpus_for(root):
    path = root / "documents.jsonl"
    return _corpus(path, stamp(path))


@lru_cache(maxsize=1)
def _vectors(path, version, key):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        if saved["key"].item() != key:
            raise ValueError("向量缓存与当前语料不一致，请重新构建。")
        return np.ascontiguousarray(saved["vectors"], dtype=np.float32)


@lru_cache(maxsize=1)
def encoder():
    return r.encode_fn(offline=True)


def dense(root, corpus, query, ids):
    path = root / "documents.bge-0.npz"
    vectors = _vectors(path, stamp(path), corpus.key)
    if len(vectors) != len(corpus.rows):
        raise ValueError("向量数量与片段数不一致")
    if ids is not None:
        vectors = vectors[ids]
    q = encoder()([r.PREFIX + query])
    return r.rank_vectors(vectors, q, 50, "numpy")
