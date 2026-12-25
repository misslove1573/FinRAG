"""向同一个运行中的 FastAPI 服务发送查询，不调用 Qwen。"""

import argparse
import json
from statistics import median
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bm25", "hybrid"], default="bm25")
    mode = p.parse_args().mode
    a = "哪些公司从事新能源汽车动力电池的研发和生产？"
    ms = []
    for i, q in enumerate(
        [a, "哪些公司从事工业机器人研发与生产？", "哪些公司研发生产3D视觉传感器？", a],
        1,
    ):
        data = json.dumps(dict(question=q, mode=mode, top=5)).encode()
        req = Request(
            "http://127.0.0.1:8010/search",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=240) as resp:
            result = json.load(resp)
        if result["status"] != "retrieved":
            raise SystemExit(result["message"])
        ms.append(result["retrieval_ms"])
        docs = result["evidence"]
        print(i, q, ms[-1], "ms", [d["name"] for d in docs], flush=True)
        if i == 1:
            first = docs
    print(mode, "首次", ms[0], "ms，后续三次中位数", median(ms[1:]), "ms")
    print("首尾同一问题的片段和排序完全一致：", first == docs)


if __name__ == "__main__":
    try:
        main()
    except HTTPError as e:
        raise SystemExit(e.read().decode(errors="replace"))
    except OSError as e:
        raise SystemExit(f"检查网页服务是否已启动。{e}")
