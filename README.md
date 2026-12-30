# FinRAG｜从公司资料里找业务证据

做校级大创时，我们用 Dify 搭了一个上市公司资料问答原型。项目结题后，我想把检索这部分单独拿出来做一遍，弄清楚一个问题：搜出来的公司明明和问题很相关，为什么放进答案里就不对了？

这个仓库是我后来用 Python 重新做的版本。为了让别人也能跑起来，我写了 12 家虚构公司的资料，其中有两家很容易混淆。

比如，查「哪些公司研发、生产新能源汽车动力电池」时，会看到这样一条主营业务。

> 新能源汽车动力电池热管理系统的研发和生产。

这句话出自演示数据里松湾温控的「主营业务」。关键词几乎全中了，往下读它的「公司详细介绍」，却能看到「主营液冷板与冷却泵，不生产电芯或电池包」。

FinRAG 把检索和证据筛选分成两步。先找可能相关的公司，再看原文到底支持什么结论。网页保留了每段话的字段名、原始行号和字符位置，可以查回去。

![行业检索的候选片段和来源](docs/preview.png)

## 在本地试一次

[演示数据](examples/companies.json)按字段拆分后共 36 条文档。安装依赖后，默认的 BM25 检索可以离线运行。

在项目根目录打开 Windows CMD，使用 Python 3.12。

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python demo.py
```

打开 [检索页](http://127.0.0.1:8010/)，点「行业检索」并提交。可以把松湾温控和星桥智造放在一起看。星桥智造的介绍里明确写着「在浙江设有电芯和电池包生产线」。

每次启动都会从 `examples` 重建 `local/demo`，自己的数据请另存。macOS 和 Linux 下用 `python3.12 -m venv .venv` 创建环境，运行 `source .venv/bin/activate` 后再安装依赖。

## 检索和筛选可以单独试

**检索**　[pipeline.py](pipeline.py) 用 pandas 处理缺失值、日期和字段格式。[retrieval.py](retrieval.py) 按字段切分长文本，每段最多 360 个字符，相邻段重叠 60 个字符。BM25 用相邻两个汉字组成的词项检索。开启混合检索后，BGE 再给出一份语义相近的片段列表，RRF 按两份列表里的名次合并结果。

要试混合检索，先跑过一次演示，按 Ctrl+C 停止服务，在同一窗口执行以下命令。首次构建需要下载 `BAAI/bge-small-zh-v1.5`。

```cmd
python -m pip install -r requirements-semantic.txt
python retrieval.py build
python demo.py
```

**证据筛选**　在本机启动 Ollama 并准备好 `qwen:7b`，网页选择「AI 筛选」。单用 BM25 也能试。模型可以一次看完候选，也可以逐条判断。[qa.py](qa.py) 校验返回的编号，再从候选中取原文。编号对得上，模型仍可能把配套厂商选进来。

## 逐条看会更准吗？

在开发数据上试过两道行业题，每题固定 5 段候选。批量筛选漏掉了 1 段有效证据，逐条筛选找回了这段，但两种方式都误选了 3 段。逐条筛选平均每题花了 1.47 秒，批量用了 0.67 秒。两次提示词也有差异，样本很小，所以页面保留了两种选项。

[实验记录](docs/experiments.md) 还列出了 6,212 条公司资料上的缓存测试。公开版只带虚构样本，跑出的耗时会不同。公司资料里没有定期财报，无法用它核实某一年的营收。

## 测试和接口

在另一个已激活虚拟环境的终端中运行。第二条需要网页服务，第三条需要生成过演示数据并启动 Ollama。

```cmd
python -m unittest discover -s tests -v
python bench_web.py --mode bm25
python compare_selector.py
```

[FastAPI 接口文档](http://127.0.0.1:8010/docs) 里可以分别调用 `/search` 和 `/ask`，对比筛选前后的证据。
