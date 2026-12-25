"""FinRAG · 从工作簿或示例 JSON 创建本地查询库与检索语料。"""

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

CODE, DATE = "股票代码", "注册日期"
CAP, STAFF = "注册资本（万元）", "员工人数"
TEXT = ["主营业务", "公司详细介绍", "经营范围"]
FIELDS = [
    CODE,
    "交易所代码",
    "法人代表/董事长",
    "总经理",
    "董事会秘书",
    CAP,
    DATE,
    "所在省份",
    "所在城市",
    "公司详细介绍",
    "公司官网",
    "公司邮箱",
    "办公地址",
    STAFF,
    "主营业务",
    "经营范围",
]


def read_source(path):
    if path.suffix.lower() == ".json":
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return pd.read_excel(path, sheet_name=0, dtype=str, keep_default_na=False)


def clean(raw):
    # 1. 检查列名并生成 Excel 原始行号，方便从结果追查原始单元格。
    df = raw.reset_index(drop=True).copy()
    df.columns = df.columns.str.strip()
    if set(df.columns) != set(FIELDS) or not df.columns.is_unique:
        raise ValueError(
            f"字段不匹配，缺少 {set(FIELDS) - set(df.columns)}，请检查是否有额外列或重复列"
        )
    for col in FIELDS:
        series = df[col].astype("string").str.strip()
        df[col] = series.mask(series.eq(""))
    df["source_row"] = df.index + 2
    df[CODE] = df[CODE].str.upper()
    df["交易所代码"] = df["交易所代码"].str.upper()
    if df[CODE].isna().any() or df[CODE].duplicated().any():
        raise ValueError("股票代码缺失或重复，请核对源表后重试")
    issues = []

    def flag(mask, field, reason):
        for i in df.index[mask.fillna(False)]:
            issues.append(
                dict(
                    row=int(df.at[i, "source_row"]),
                    field=field,
                    value=str(df.at[i, field]),
                    reason=reason,
                )
            )

    # 2. 非典型代码仅标记。格式规则无法判断证券身份。
    typical = df[CODE].str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)")
    flag(~typical, CODE, "非常规代码，保留待核实")
    exchange = (
        df[CODE].str.split(".").str[-1].map({"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"})
    )
    flag(
        df["交易所代码"].ne(exchange).fillna(True), "交易所代码", "核对交易所与代码后缀"
    )

    # 3. 空值维持为空。无法解析的非空值在变为空之前记录原值。
    dates = pd.to_datetime(df[DATE], format="%Y%m%d", errors="coerce")
    flag(df[DATE].notna() & dates.isna(), DATE, "无法解析日期")
    df[DATE] = dates.dt.strftime("%Y-%m-%d")
    for col in (CAP, STAFF):
        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.ge(0) & values.lt(float("inf"))
        if col == STAFF:
            valid &= values.mod(1).eq(0)
        flag(df[col].notna() & ~valid.fillna(False), col, "数值异常，置空")
        df[col] = values.where(valid).astype("Int64" if col == STAFF else "Float64")
    return df, issues


def documents(df):
    # 分字段保留证据，避免经营范围中的许可事项被当作主营业务。
    for row in df.to_dict("records"):
        for field in TEXT:
            text = row[field]
            if pd.notna(text):
                yield dict(
                    id=f"{row[CODE]}|{field}",
                    code=row[CODE],
                    field=field,
                    source_row=row["source_row"],
                    text=text,
                )


def build(source, out):
    raw = read_source(source)
    df, issues = clean(raw)
    out.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(out / "companies.db") as conn:
        df.to_sql("companies", conn, if_exists="replace", index=False)
        conn.execute('CREATE UNIQUE INDEX by_code ON companies("股票代码")')
    conn.close()
    counts = dict.fromkeys(TEXT, 0)
    with (out / "documents.jsonl").open("w", encoding="utf-8") as f:
        for doc in documents(df):
            counts[doc["field"]] += 1
            print(json.dumps(doc, ensure_ascii=False), file=f)
    report = dict(
        input_rows=len(raw),
        output_rows=len(df),
        unique_codes=df[CODE].nunique(),
        missing=df[FIELDS].isna().sum().to_dict(),
        documents=counts,
        total_documents=sum(counts.values()),
        review=issues,
    )
    (out / "quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("local/demo"))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out), ensure_ascii=False, indent=2))
