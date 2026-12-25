import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import retrieval_cache as c


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "documents.jsonl"
        self.file.write_text(
            "\n".join(
                json.dumps(dict(field="主营业务", text=t))
                for t in ("工业机器人", "机器人", "机器人", "芯片", "芯片研发生产")
            ),
            encoding="utf8",
        )
        self.corpus = c.corpus_for(self.root)
        self.addCleanup(c.encoder.cache_clear)

    def test_same(self):
        for q in ("机器人", "工业机器人", "芯片芯片", "无匹配", "生产研发"):
            self.assertEqual(self.corpus.rank(q), c.r.bm25(self.corpus.rows, q)[:50])

    def test_reload(self):
        self.assertIs(self.corpus, c.corpus_for(self.root))
        self.file.write_text("", encoding="utf8")
        self.assertEqual(c.corpus_for(self.root).rows, [])

    def test_fake_vectors(self):
        np.savez(
            self.root / "documents.bge-0.npz", key=self.corpus.key, vectors=np.eye(5)
        )
        with patch.object(
            c.r, "encode_fn", return_value=lambda texts: np.eye(5)[[2]]
        ) as load:
            self.assertEqual(c.dense(self.root, self.corpus, "机器人", None)[0], 2)
            self.assertEqual(c.dense(self.root, self.corpus, "机器人", [0, 2])[0], 1)
            self.assertEqual(load.call_count, 1)

    def test_mismatch(self):
        np.savez(self.root / "documents.bge-0.npz", key="stale", vectors=np.eye(5))
        with self.assertRaises(ValueError):
            c.dense(self.root, self.corpus, "test", None)
