import io
import json
import unittest
from unittest.mock import patch

import qa as v


class Selector(unittest.TestCase):
    docs = [
        dict(id=i, name="企业", code="示例", field="主营业务", text="原始资料")
        for i in (1, 2)
    ]

    def test_group(self):
        q = "哪些公司从事工业机器人研发与生产？"
        self.assertEqual(v.scope(q, None, {"1": ("机器人", "")}), (None, q))

    def test_company(self):
        self.assertEqual(v.scope("主营业务", "机器人", {"1": ("机器人", "")})[0], "1")

    def test_invalid(self):
        for ids in [[True], [0], ["1"], [3], [1, 9]]:
            with self.assertRaises(ValueError):
                v.validate({"ids": ids}, self.docs)

    def test_empty(self):
        self.assertEqual(v.validate({"ids": []}, self.docs), [])

    def test_fake_quote(self):
        with self.assertRaises(ValueError):
            v.validate({"ids": [1], "quote": "虚假内容"}, self.docs)

    def test_dedup(self):
        self.assertEqual(v.validate({"ids": [2, 2]}, self.docs), self.docs[1:])

    @patch("qa.retrieve")
    def test_refusal(self, r):
        self.assertEqual(v.run("某公司季度净利润是多少"), [])
        r.assert_not_called()

    def test_mock_api(self):
        response = io.BytesIO(
            json.dumps({"message": {"content": '{"ids":[1]}'}}).encode()
        )
        with patch("qa.urlopen", return_value=response) as api:
            self.assertIs(v.select("问题", self.docs, "qwen:7b")[0], self.docs[0])
            self.assertEqual(json.loads(api.call_args.args[0].data)["model"], "qwen:7b")
