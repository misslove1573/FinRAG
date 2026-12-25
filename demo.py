"""从虚构数据建立独立的可复现演示库。"""

import shutil
from pathlib import Path

from company_names import read_names
from finrag_web import app
from pipeline import build

BASE = Path(__file__).resolve().parent


def prepare():
    out = BASE / "local" / "demo"
    names = BASE / "examples" / "names.csv"
    read_names(names)
    report = build(BASE / "examples" / "companies.json", out)
    shutil.copyfile(names, out / "company_names.csv")
    print("虚构样例记录", report["output_rows"], "文档", report["total_documents"])


if __name__ == "__main__":
    import uvicorn

    prepare()
    uvicorn.run(app, host="127.0.0.1", port=8010)
