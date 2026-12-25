import csv
import unicodedata
from pathlib import Path

FILE = Path("local/demo/company_names.csv")
SEED = {}


def norm(value):
    return "".join(unicodedata.normalize("NFKC", value).upper().split())


def read_names(path):
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):

            def get(*keys):
                return next(
                    (r[k].strip() for k in keys if r.get(k) and r[k].strip()), ""
                )

            code = get("ts_code", "股票代码").upper()
            pair = (
                get("name", "证券简称", "股票简称"),
                get("fullname", "公司全称", "股票全称"),
            )
            if not code or "." not in code or not any(pair):
                raise ValueError(
                    "需要带后缀的 ts_code 和 name 或 fullname。请核对 CSV 表头和空行"
                )
            if code in mapping and mapping[code] != pair:
                raise ValueError(f"{code} 存在不同名称，请核对日期后再导入")
            mapping[code] = pair
    if not mapping:
        raise ValueError("名称表为空")
    return mapping


def directory(path=FILE):
    return {**SEED, **(read_names(path) if path.exists() else {})}


def resolve(question, explicit, mapping):
    q = norm(explicit or question)
    hits = {}
    for code, pair in mapping.items():
        for alias in pair:
            a = norm(alias)
            if a and (q == a if explicit else len(a) >= 3 and a in q):
                hits.setdefault(a, set()).add(code)
    if explicit and not hits:
        raise ValueError("名称未收录，请确认名称表或改用股票代码")
    longest = [a for a in hits if not any(a != b and a in b for b in hits)]
    codes = {c for a in longest for c in hits[a]}
    if len(codes) > 1:
        raise ValueError(
            "匹配多个代码，请一次指定一家公司：" + ", ".join(sorted(codes))
        )
    if not codes:
        return None, question
    rest = norm(question)
    for a in longest:
        rest = rest.replace(a, "")
    return codes.pop(), rest.strip("的 ，,。?？")
