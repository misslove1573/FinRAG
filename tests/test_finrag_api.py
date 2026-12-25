import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import finrag_api as api

DOC = dict(
    id=1,
    name="样例",
    code="EX",
    field="主营业务",
    source_row=2,
    start=0,
    text="样例资料",
)


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        mock = patch.object(api.v, "retrieve", return_value=[DOC])
        self.retrieve = mock.start()
        self.addCleanup(mock.stop)

    def post(self, **kw):
        return self.client.post("/ask", json={"question": "主营业务", **kw})

    def test_invalid(self):
        for args in [dict(question=" "), dict(top=9), dict(strategy="x")]:
            self.assertEqual(self.post(**args).status_code, 422)

    def test_scope(self):
        self.assertEqual(
            self.post(question="净利润是多少").json()["status"], "out_of_scope"
        )
        self.retrieve.assert_not_called()

    def test_search(self):
        r = self.client.post("/search", json={"question": "资料"})
        self.assertEqual(r.json()["evidence"], [DOC])

    def test_batch(self):
        with patch.object(api.v, "select", return_value=[DOC]):
            self.assertEqual(self.post().json()["status"], "selected")

    def test_each(self):
        with patch.object(api, "select_each", return_value=[]):
            self.assertEqual(
                self.post(strategy="each").json()["status"], "no_selection"
            )

    def test_offline(self):
        with patch.object(api.v, "select", side_effect=ConnectionRefusedError()):
            self.assertEqual(self.post().status_code, 503)
        self.assertFalse(api.gpu.locked())

    def test_busy(self):
        with api.gpu:
            self.assertEqual(self.post().status_code, 429)

    def test_missing_cache(self):
        self.retrieve.side_effect = SystemExit("cache")
        self.assertEqual(self.post().status_code, 503)
