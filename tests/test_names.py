import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from company_names import read_names, resolve

SEED = {"990000.SZ": ("星桥智造", "星桥智造示例股份有限公司")}


class NamesTest(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(
            resolve("星桥智造的主营业务", None, SEED), ("990000.SZ", "主营业务")
        )
        self.assertEqual(
            resolve("主营业务", "星桥智造示例股份有限公司", SEED),
            ("990000.SZ", "主营业务"),
        )

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            resolve("主营业务", "同名", {"1.SH": ("同名", ""), "2.SZ": ("同名", "")})
        with self.assertRaises(ValueError):
            resolve("主营业务", "未知", SEED)

    def test_topic(self):
        self.assertEqual(
            resolve("三维视觉传感器", None, SEED), (None, "三维视觉传感器")
        )

    def test_csv(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "names.csv"
            path.write_text(
                "ts_code,name,fullname\n000001.sz,示例甲,\n000002.SZ,示例乙,示例乙公司\n",
                encoding="utf-8-sig",
            )
            self.assertEqual(
                read_names(path),
                {"000001.SZ": ("示例甲", ""), "000002.SZ": ("示例乙", "示例乙公司")},
            )
            with path.open("a", encoding="utf8") as f:
                f.write("000001.SZ,冲突名,\n")
            with self.assertRaises(ValueError):
                read_names(path)
