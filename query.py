"""用只读 SQL 对比总行数与非空字段数。"""

import argparse
import sqlite3
from pathlib import Path


def summary(db, province=None):
    sql = """SELECT COUNT(*), COUNT(员工人数), SUM(CASE WHEN 员工人数 > 1000 THEN 1 ELSE 0 END)
             FROM companies"""
    params = ()
    if province:
        sql += " WHERE 所在省份 = ?"
        params = (province,)
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        total, known, large = conn.execute(sql, params).fetchone()
        return total, total - known, large or 0
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db", type=Path)
    parser.add_argument("--province")
    args = parser.parse_args()
    total, unknown, large = summary(args.db, args.province)
    print(
        f"{args.province or '全部'}：共 {total} 条，员工人数未知 {unknown} 条，已知超过 1000 人的有 {large} 条"
    )
