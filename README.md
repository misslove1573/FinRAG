# FinRAG · 公司业务检索与证据筛选

输入“哪些公司从事新能源汽车动力电池的研发和生产？”，系统会召回生产商、上游材料商和配套服务商的相关资料。启用本地模型后，可进一步筛选支持问题的片段，并查看字段、来源行和字符偏移。

![虚构数据检索示例](docs/preview.png)

公开演示含 12 家虚构公司、36 条字段文档。名称、证券代码和业务描述均为演示构造。真实工作簿、历史项目资产和模型权重不随仓库发布。

## 快速开始

使用 Python 3.12。在项目根目录的 Windows CMD 中运行以下命令。安装依赖后，基础演示可离线使用，无需显卡和模型服务。

~~~bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe demo.py
~~~

macOS 或 Linux 可用 python3.12 -m venv .venv 创建环境，并将后续命令中的解释器换成 .venv/bin/python。

打开 [网页](http://127.0.0.1:8010/) 或 [交互式接口文档](http://127.0.0.1:8010/docs)。点击“行业检索”示例后提交。默认使用 BM25 召回候选。比较“星桥智造”和“松湾温控”的原文，前者生产电池系统，后者提供热管理系统。启动脚本每次会从 examples 重建 local/demo，请将自己的数据存放在其他目录。

## 可选功能

- 语义检索：在另一个终端运行下方两条命令。首次构建需要下载 BAAI/bge-small-zh-v1.5。成功后重启演示服务，选择“混合检索”。Web 使用 NumPy 精确向量排序。可选的 FAISS 命令行后端需要另装 faiss-cpu。
- 模型筛选：在本机启动 Ollama 并确保 ollama list 中有 qwen:7b。切换到“AI 筛选”，选择批量或逐条。该功能也可与 BM25 搭配。当前仅显示原文摘录，模型可能误选或遗漏。缺少定期财报，部分财务问题由关键词规则拦截。

~~~bat
.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
.venv\Scripts\python.exe retrieval.py build
~~~

## 系统设计

| 模块 | 实现 |
| --- | --- |
| pipeline.py、query.py | pandas 校验字段、规范日期和缺失值，生成 SQLite、JSONL 与质量报告。SQL 统计使用独立命令行入口 |
| company_names.py、qa.py | 公司别名匹配与行业问句判断，按代码限定候选，处理重名和代码冲突 |
| retrieval.py、retrieval_cache.py | 360 字符分块、60 字符重叠，中文二元词 BM25 和 BGE 向量召回，RRF 融合，进程内复用索引和编码器 |
| qa.py、compare_selector.py | 批量选择证据编号或逐条判断支持程度，Python 校验编号并提取原文 |
| finrag_api.py、finrag_web.py、web/ | FastAPI 提供 GET /health、POST /search 和 POST /ask，页面展示证据和分段耗时 |

## 验证

在项目根目录执行。第二条需要演示服务，第三条需要先生成样例并启动本地 Ollama。

~~~bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe bench_web.py --mode bm25
.venv\Scripts\python.exe compare_selector.py
~~~

参阅 [性能记录与复现边界](docs/experiments.md)。本项目仅用于本地演示，默认单进程，繁忙时返回 429。行业词与简称重叠时可能误判，建议检查筛选前候选与原始证据。
