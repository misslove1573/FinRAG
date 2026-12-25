"""本地 FinRAG 接口。通过 python finrag_api.py 启动。"""

import json
from threading import Lock
from time import perf_counter
from typing import Literal
from urllib.error import HTTPError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import qa as v
from compare_selector import select_each

MODEL = "qwen:7b"
app = FastAPI(
    title="FinRAG · 公司资料检索",
    version="1.0",
    description="返回候选公司和可追溯的资料片段。模型筛选可能误选或漏选。",
)
gpu = Lock()


class Search(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(
        min_length=1,
        max_length=200,
        examples=["哪些公司从事新能源汽车动力电池的研发和生产？"],
    )
    company: str | None = Field(
        None,
        examples=[None],
        min_length=1,
        max_length=100,
        description="可选，公司简称或全称",
    )
    mode: Literal["hybrid", "bm25"] = "bm25"
    top: int = Field(5, ge=1, le=8, strict=True)


class Ask(Search):
    strategy: Literal["batch", "each"] = "batch"


class Evidence(BaseModel):
    id: int
    name: str
    code: str
    field: str
    source_row: int
    start: int
    text: str


class Result(BaseModel):
    status: Literal[
        "retrieved", "selected", "out_of_scope", "no_candidates", "no_selection"
    ]
    message: str
    strategy: str | None
    candidates: int
    evidence: list[Evidence]
    retrieval_ms: int
    selection_ms: int


@app.get("/health", summary="检查本机服务和索引文件")
def health():
    online = available = False
    try:
        with urlopen(v.API.rsplit("/", 1)[0] + "/tags", timeout=2) as response:
            models = json.load(response)["models"]
            available = any(item.get("name") == MODEL for item in models)
            online = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {
        "api": True,
        "ollama": online,
        "model": MODEL,
        "model_available": available,
        "documents": (v.ROOT / "documents.jsonl").is_file(),
        "names": (v.ROOT / "company_names.csv").is_file(),
        "vectors": (v.ROOT / "documents.bge-0.npz").is_file(),
    }


def process(req):
    strategy = getattr(req, "strategy", None)
    info = dict(strategy=strategy, candidates=0, retrieval_ms=0, selection_ms=0)

    def result(status, message, docs=None):
        return Result(status=status, message=message, evidence=docs or [], **info)

    if v.FINANCE.search(req.question):
        return result("out_of_scope", "公司资料库缺少可核验的财报或行情数据。")
    # 单个推理任务占用显卡。并发时及时返回，防止堆积或显存不足。
    if not gpu.acquire(blocking=False):
        raise HTTPException(429, "正在处理另一条查询，请稍后重试。")
    try:
        start = perf_counter()
        try:
            docs = v.retrieve(req.question, req.company, req.top, req.mode)
        except (SystemExit, OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "检查语料、向量文件与 BGE 缓存。可用 bm25 排查。"
            ) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        info.update(
            candidates=len(docs), retrieval_ms=round((perf_counter() - start) * 1000)
        )
        if not docs:
            return result("no_candidates", "未检索到候选。")
        if strategy is None:
            return result("retrieved", "检索候选，尚未经过模型判断。", docs)
        start = perf_counter()
        try:
            selected = (v.select if strategy == "batch" else select_each)(
                req.question, docs, MODEL
            )
        except HTTPError as exc:
            raise HTTPException(
                502, f"Ollama HTTP {exc.code}，请检查 qwen:7b。"
            ) from exc
        except OSError as exc:
            raise HTTPException(
                503,
                "本机 Ollama 不可用或超时，请运行 ollama serve 并检查 ollama list。",
            ) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(502, "模型输出无法解析或证据编号无效。") from exc
        info["selection_ms"] = round((perf_counter() - start) * 1000)
        if not selected:
            return result("no_selection", "模型未选出证据，可通过 /search 查看候选。")
        return result(
            "selected", "以下为模型筛选的原文片段，请核对业务范围。", selected
        )
    finally:
        gpu.release()


@app.post("/search", summary="只检索，不调用 Ollama")
def search(req: Search) -> Result:
    return process(req)


@app.post("/ask", summary="检索并筛选原文证据")
def ask(req: Ask) -> Result:
    return process(req)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8010)
