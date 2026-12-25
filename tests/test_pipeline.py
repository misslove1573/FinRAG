import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from pipeline import CODE, DATE, STAFF, build, clean, documents, read_source
from query import summary

SAMPLE = Path(__file__).with_name("sample.json")


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.raw = read_source(SAMPLE)

    def test_clean(self):
        df, issues = clean(self.raw)
        self.assertEqual(issues, [])
        self.assertEqual(df.at[0, DATE], "2020-02-29")
        self.assertEqual(df.at[0, "主营业务"], "仓储机器人研发")
        self.assertTrue(pd.isna(df.at[1, STAFF]))

    def test_code_review(self):
        self.raw.loc[0, CODE] = " TEST.sz "
        df, issues = clean(self.raw)
        self.assertEqual(df.at[0, CODE], "TEST.SZ")
        self.assertEqual(issues[0]["row"], 2)

    def test_duplicate(self):
        self.raw.loc[0, CODE] = self.raw.loc[1, CODE]
        with self.assertRaises(ValueError):
            clean(self.raw)

    def test_invalid(self):
        self.raw.loc[0, DATE] = "20230229"
        self.raw.loc[0, STAFF] = -1
        df, issues = clean(self.raw)
        self.assertEqual(len(issues), 2)
        self.assertTrue(df.loc[0, [DATE, STAFF]].isna().all())

    def test_docs(self):
        df, _ = clean(self.raw)
        docs = list(documents(df))
        self.assertEqual(len(docs), 8)
        self.assertEqual(len({d["id"] for d in docs}), 8)
        self.assertEqual(docs[0]["source_row"], 2)

    def test_sql(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            build(SAMPLE, path)
            self.assertEqual(summary(path / "companies.db"), (3, 1, 1))
            self.assertEqual(summary(path / "companies.db", "浙江"), (2, 1, 0))
            self.assertEqual(summary(path / "companies.db", "不存在"), (0, 0, 0))
