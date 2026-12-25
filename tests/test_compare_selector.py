import io
import json
import unittest
from unittest.mock import patch

import compare_selector as c


class Evaluation(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(c.counts({1, 2}, {2, 3}), (1, 1, 1))

    def test_empty(self):
        self.assertIn("无定义", c.metrics(0, 0, 1))

    def test_response(self):
        d = dict(name="虚构", field="主营业务", text="示例", id=1)
        for label in c.OPTIONS + ["invalid"]:
            stream = io.BytesIO(
                json.dumps(
                    {"message": {"content": json.dumps({"verdict": label})}}
                ).encode()
            )
            with patch("compare_selector.urlopen", return_value=stream) as request:
                if label == "invalid":
                    with self.assertRaises(ValueError):
                        c.judge("问题", d)
                else:
                    self.assertEqual(c.judge("问题", d), label)
                data = json.loads(request.call_args.args[0].data)
                self.assertNotIn(
                    "id", json.loads(data["messages"][1]["content"])["材料"]
                )
