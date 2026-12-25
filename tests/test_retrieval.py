import json
import tempfile
import unittest
from pathlib import Path

from retrieval import CODE, bm25, chunks, fuse


class SearchTests(unittest.TestCase):
    def test_rank(self):
        rows = [{"text": x, "field": "介绍"} for x in ["交通运输", "机器人视觉"]]
        self.assertEqual(bm25(rows, "机器人视觉"), [1])
        self.assertEqual(bm25(rows, "不存在"), [])

    def test_filter(self):
        self.assertEqual(
            CODE.search("查688322.sh 主营业务").group().upper(), "688322.SH"
        )
        self.assertEqual(CODE.search("T00018.SH").group(), "T00018.SH")

    def test_fusion(self):
        self.assertEqual(fuse([0, 1], [2, 1])[0], 1)

    def test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "demo.jsonl"
            p.write_text(
                json.dumps(dict(text="abcdefgh", source_row=2)), encoding="utf8"
            )
            docs = list(chunks(p, 5, 2))
            self.assertEqual([d["text"] for d in docs], ["abcde", "defgh"])
            self.assertEqual(docs[1]["source_row"], 2)
