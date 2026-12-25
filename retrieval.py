"""FinRAG local retrieval. BM25 uses only Python's standard library."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

MODEL = "BAAI/bge-small-zh-v1.5"
PREFIX = "为这个句子生成表示以用于检索相关文章："
CODE = re.compile(r"(?<!\d)(\d{6}|T\d{5})(?:\.(SH|SZ|BJ))?(?!\d)", re.I)


def chunks(path, size=360, overlap=60):
    if not 0 <= overlap < size:
        raise ValueError("需要 0 <= overlap < size")
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        text = d["text"].strip()
        for start in range(0, len(text), size - overlap):
            yield {**d, "text": text[start : start + size], "start": start}
            if start + size >= len(text):
                break


def terms(text):
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for i in range(len(word) - 1):
                yield word[i : i + 2]


def bm25(rows, query, k1=1.5, b=0.75):
    # 只保存包含查询词的倒排列表，方便首次运行和检查每个词的贡献。
    postings = {t: [] for t in terms(query)}
    lengths = []
    for i, row in enumerate(rows):
        counts = Counter(terms(row["field"] + " " + row["text"]))
        lengths.append(sum(counts.values()))
        for term, hits in postings.items():
            if term in counts:
                hits.append((i, counts[term]))
    n = len(rows)
    avg = sum(lengths) / max(1, n) or 1
    scores = Counter()
    for hits in postings.values():
        idf = math.log1p((n - len(hits) + 0.5) / (len(hits) + 0.5))
        for i, freq in hits:
            norm = 1 - b + b * lengths[i] / avg
            scores[i] += idf * freq * (k1 + 1) / (freq + k1 * norm)
    return [i for i, _ in scores.most_common()]


def fuse(*rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (k + rank)
    return [i for i, _ in scores.most_common()]


def encode_fn(offline=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("BGE device =", device)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=offline)
    model = (
        AutoModel.from_pretrained(MODEL, use_safetensors=True, local_files_only=offline)
        .to(device)
        .eval()
    )

    @torch.inference_mode()
    def encode(texts):
        inputs = tok(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs.input_ids.shape[1] > 512:
            raise ValueError("超过 512 tokens，请缩短查询或减小 chunks 的 size 后重建")
        cls = model(**inputs.to(device)).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=1).float().cpu().numpy()

    return encode


def build(rows, cache, key, batch):
    import numpy as np

    encode = encode_fn()
    parts = []
    for start in range(0, len(rows), batch):
        group = rows[start : start + batch]
        parts.append(encode([d["field"] + "：" + d["text"] for d in group]))
        if start % (batch * 20) == 0 or start + batch >= len(rows):
            print(min(start + batch, len(rows)), "/", len(rows), flush=True)
    vectors = np.vstack(parts)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, key=key, vectors=vectors)
    tmp.replace(cache)
    print("saved", cache, vectors.shape)


def rank_vectors(vectors, q, depth, backend):
    """Normalized vectors: exact cosine ranking by dot product."""
    import numpy as np

    limit = min(depth, len(vectors))
    if backend == "numpy":
        return np.argsort(-(vectors @ q[0]), kind="stable")[:limit].tolist()

    # Only this child imports FAISS. The BGE process never loads it.
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "inputs.npz"
        result = Path(folder) / "ids.npy"
        np.savez(data, vectors=vectors, q=q)
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_faiss",
                str(data),
                str(result),
                str(limit),
            ]
        )
        if proc.returncode or not result.exists():
            raise SystemExit(
                "FAISS 子进程失败。去掉 --backend faiss 使用 NumPy 精确检索。"
            )
        return np.load(result, allow_pickle=False).tolist()


def faiss_worker(src, dst, limit):
    import faiss
    import numpy as np

    with np.load(src, allow_pickle=False) as data:
        v, q = data["vectors"], data["q"]
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    _, indices = index.search(q, int(limit))
    np.save(dst, indices[0])


def dense(cache, key, query, ids, depth, backend="numpy"):
    import os

    import numpy as np

    os.environ["HF_HUB_OFFLINE"] = "1"
    with np.load(cache, allow_pickle=False) as saved:
        if saved["key"].item() != key:
            raise ValueError("缓存与当前语料不匹配，请核对语料和 --limit")
        vectors = np.ascontiguousarray(saved["vectors"][ids], dtype=np.float32)
    try:
        q = encode_fn(offline=True)([PREFIX + query])
    except OSError as exc:
        raise SystemExit(f"请核对本地 BGE 模型缓存，保留已有 npz 文件。{exc}") from exc
    print("检索后端", backend)
    return rank_vectors(vectors, q, depth, backend)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["bm25", "build", "dense", "hybrid"])
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--data", type=Path, default=Path("local/demo/documents.jsonl"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="仅测试前 N 个片段")
    p.add_argument("--backend", choices=["numpy", "faiss"], default="numpy")
    p.add_argument("--company", help="精确限定一家公司的简称或全称")
    a = p.parse_args()
    if a.batch < 1 or a.top < 1 or a.limit < 0:
        p.error("请检查 batch、top 和 limit")
    if not a.data.is_file():
        p.error(f"找不到 {a.data}，请在项目根目录运行")
    rows = list(chunks(a.data))
    if a.limit:
        rows = rows[: a.limit]
    if not rows:
        p.error("语料为空")
    print("检索片段", len(rows))
    cache = a.data.with_name(f"{a.data.stem}.bge-{a.limit}.npz")
    key = hashlib.sha256(
        (MODEL + json.dumps(rows, ensure_ascii=False)).encode()
    ).hexdigest()
    if a.mode == "build":
        return build(rows, cache, key, a.batch)
    if not a.query.strip():
        p.error("请输入问题")
    from company_names import directory, resolve

    names = directory(a.data.with_name("company_names.csv"))
    try:
        company, query = resolve(a.query, a.company, names)
    except ValueError as exc:
        p.error(str(exc))
    matches = list(CODE.finditer(query))
    if len(matches) > 1:
        p.error("一次只支持一个股票代码")
    target = matches[0].group().upper() if matches else None
    if company and target and target not in (company, company.split(".")[0]):
        p.error("股票代码和公司名称冲突")
    code = company or target
    ids = [
        i
        for i, d in enumerate(rows)
        if not code or code in (d["code"].upper(), d["code"].upper().split(".")[0])
    ]
    if not ids:
        return print("该代码在当前语料中无记录")
    selected = [rows[i] for i in ids]
    query = CODE.sub(" ", query).strip()
    if company:
        print("公司限定", company)
    depth = max(50, a.top * 5)
    rankings = []
    if not query:
        rankings.append(list(range(len(ids))))
    else:
        if a.mode in ("bm25", "hybrid"):
            rankings.append(bm25(selected, query)[:depth])
        if a.mode in ("dense", "hybrid"):
            if not cache.exists():
                p.error("请先用 build 和相同的 --limit 建立向量缓存")
            rankings.append(dense(cache, key, query, ids, depth, a.backend))
    seen = set()
    for i in fuse(*rankings):
        d = selected[i]
        if d["code"] in seen and not code:
            continue
        seen.add(d["code"])
        label = " / ".join(x for x in names.get(d["code"], ()) if x) or "名称待补"
        print(
            f"{label} | {d['code']} | {d['field']} | 样例表第 {d['source_row']} 行 | 偏移 {d['start']}"
        )
        print(d["text"][:180])
        if code:
            a.top -= 1
            if not a.top:
                break
        elif len(seen) >= a.top:
            break
    if not seen:
        print("无关键词命中")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 5 and sys.argv[1] == "_faiss":
        faiss_worker(*sys.argv[2:])
    else:
        main()
