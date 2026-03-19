# LanceDB 使用指南

## 1. LanceDB 是什么？

- **面向 AI 的原生设计**：专门用来存储和检索向量，是 LLM、RAG（检索增强生成）和图像搜索的核心数据格式。
- **无服务器架构**：与 MySQL 不同，LanceDB 不需要安装独立的服务端后台进程。它是嵌入式的，直接作为库集成在 Python 代码中，数据存储在本地磁盘文件中。
- **基于 Lance 格式**：底层使用 Lance 列式存储格式，处理大规模数据集（PB级）时非常高效，支持零拷贝读取。
- **支持混合搜索**：不仅支持向量相似度搜索，还支持标量过滤，可以在向量搜索时用 `.where("price > 100")` 链式调用过滤。
- **生态集成**：与 LangChain、LlamaIndex 等主流 AI 框架无缝集成。

## 2. LanceDB 的 CRUD 和 MySQL 对比

LanceDB 支持完整的 CRUD（增删改查），但在"读"的核心逻辑上有很大区别。

| 特性 | MySQL | LanceDB |
|------|-------|---------|
| 核心数据 | 结构化数据（行/列） | 向量 + 元数据 |
| 创建 | `INSERT INTO` | `table.add(data)` |
| 读取(搜索) | `SELECT ... WHERE` | `table.search(vector).limit(n).to_pandas()` |
| 过滤 | `WHERE price > 100` | `.where("price > 100")` 链式调用 |
| 全量读取 | `SELECT * FROM table` | `table.to_pandas()` |
| 更新 | `UPDATE ... SET` | `table.update(where="...", values={...})` |
| 删除 | `DELETE FROM ... WHERE` | `table.delete("条件表达式")` |
| 事务 | 强大的 ACID 事务 | 支持 ACID 事务 |
| 部署 | 需要启动服务端 | 嵌入式，无需服务端 |

**关键区别**：
- MySQL 的"读"是找精确匹配的记录（如 `id = 1`）
- LanceDB 的"读"核心是**语义搜索**（找和查询向量最相似的记录），返回结果自带 `_distance` 相似度距离
- LanceDB 的过滤通过 `.where()` 链式调用实现，而不是独立的 SQL 查询

## 3. 基本使用教程

### 安装

```bash
pip install lancedb numpy pyarrow pandas
```

### 完整 CRUD 代码示例

```python
import lancedb
import numpy as np

# 1. 连接数据库（指定本地目录，无需端口）
db = lancedb.connect("./my_lancedb_data")

# 2. 创建表并添加数据 (Create)
# 最简单：直接传入字典列表，LanceDB 自动推断 schema
data = [
    {"vector": np.random.rand(128).tolist(), "name": "iPhone 15",   "price": 799.0},
    {"vector": np.random.rand(128).tolist(), "name": "Samsung S24", "price": 699.0},
    {"vector": np.random.rand(128).tolist(), "name": "MacBook Pro", "price": 1999.0},
]

# mode="overwrite" → 表已存在则覆盖；不加 mode → 表已存在则报错
table = db.create_table("products", data, mode="overwrite")
print(f"当前数据量: {table.count_rows()}")

# 追加数据
table.add([
    {"vector": np.random.rand(128).tolist(), "name": "iPad Air", "price": 599.0}
])

# 3. 读取/搜索数据 (Read)

# 方式 A: 向量搜索（核心用法）
query_vector = data[0]["vector"]
results = table.search(query_vector).limit(2).to_pandas()
print(results[["name", "price", "_distance"]])
# _distance 越小 = 越相似（默认 L2 距离）

# 方式 B: 向量搜索 + 过滤条件（混合搜索）
results = (
    table.search(query_vector)
    .where("price > 700")       # 在向量搜索基础上加过滤
    .limit(5)
    .to_pandas()
)

# 方式 C: 全量读取（不做向量搜索）
all_data = table.to_pandas()
print(all_data[["name", "price"]])

# 4. 更新数据 (Update)
table.update(where="name = 'iPhone 15'", values={"price": 750.0})

# 5. 删除数据 (Delete)
table.delete("price = 1999.0")
print(f"删除后的数据量: {table.count_rows()}")
```

## 4. 重要补充

### 4.1 创建表的两种方式

```python
# 方式一：传入数据自动推断 schema（推荐，最简单）
table = db.create_table("my_table", data, mode="overwrite")

# 方式二：先定义 schema 再创建空表
import pyarrow as pa
schema = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), list_size=128)),
    pa.field("name", pa.string()),
    pa.field("price", pa.float32()),
])
table = db.create_table("my_table", schema=schema)
```

### 4.2 搜索结果的 _distance 字段

向量搜索结果自动包含 `_distance` 列，表示查询向量与结果的距离。
默认使用 L2（欧几里得距离），值越小越相似。

### 4.3 易错点：.where() 才是正确的过滤方式

```python
# 正确：链式 .where() 过滤
results = table.search(vector).where("price > 100").limit(5).to_pandas()

# 错误：LanceDB 0.30 不支持 table.query("SQL语句") 写法
# sql_results = table.query("SELECT * FROM products WHERE price > 700")
```

### 4.4 打开已有表 / 管理表

```python
table = db.open_table("products")       # 打开已有表
names = db.list_tables()                 # 列出所有表名（推荐，返回 ListTablesResponse）
names = db.table_names()                 # 旧版（已废弃，用 list_tables 替代）
db.drop_table("products")               # 删除整张表
db.rename_table("old_name", "new_name") # 重命名表
db.drop_all_tables()                    # 删除所有表
db.drop_database()                      # 删除整个数据库
```

---

## 5. 完整 Python API 参考（基于官方文档）

以下内容基于 [LanceDB Python API Reference](https://lancedb.github.io/lancedb/python/python/)。

### 5.1 连接 API — `lancedb.connect()`

```python
import lancedb

# 本地目录
db = lancedb.connect("./my_data")
db = lancedb.connect("~/.lancedb")

# 对象存储（S3/GCS）
db = lancedb.connect("s3://my-bucket/lancedb",
                     storage_options={"aws_access_key_id": "***"})

# LanceDB Cloud（需要 API Key）
db = lancedb.connect("db://my_database", api_key="ldb_...")
```

关键参数：
- `uri`: 数据库路径（本地目录/S3/Cloud）
- `api_key`: LanceDB Cloud 密钥
- `read_consistency_interval`: 多进程读一致性间隔，None=不检查（默认），`timedelta(0)`=强一致性
- `storage_options`: 存储后端额外配置

### 5.2 表操作 API — `Table`

#### 基本属性

```python
table.name         # 表名
table.version      # 当前版本号
table.schema       # PyArrow Schema
table.count_rows()              # 总行数
table.count_rows("price > 100") # 带过滤的行数
```

#### 数据输出

```python
table.to_pandas()  # → pandas.DataFrame
table.to_arrow()   # → pyarrow.Table
table.to_polars()  # → polars.DataFrame（需安装 polars）
table.to_lance()   # → lance.LanceDataset（底层数据集）
```

#### 添加数据 — `add()`

```python
# 追加（默认）
table.add([{"vector": [1.0, 2.0], "name": "new_item"}])

# 覆盖写入
table.add(data, mode="overwrite")

# 处理异常向量
table.add(data, on_bad_vectors="drop")   # 丢弃坏向量
table.add(data, on_bad_vectors="fill", fill_value=0.0)  # 用 0 填充
```

#### Upsert 操作 — `merge_insert()`

类似 SQL 的 `INSERT ... ON CONFLICT UPDATE`，一次事务中可增/改/删：

```python
import pyarrow as pa

new_data = pa.table({"id": [2, 3, 4], "name": ["x", "y", "z"]})
table.merge_insert("id") \
     .when_matched_update_all() \
     .when_not_matched_insert_all() \
     .execute(new_data)
```

#### 更新 — `update()`

```python
# 用固定值更新
table.update(where="name = 'iPhone'", values={"price": 750.0})

# 用 SQL 表达式更新（可引用已有列）
table.update(values_sql={"price": "price * 0.9"})  # 所有商品打九折
table.update(where="category = 'food'", values_sql={"price": "price - 10"})
```

#### 删除 — `delete()`

```python
table.delete("price > 1000")
table.delete("name = 'test'")
table.delete("id IN (1, 2, 3)")
```

#### 列操作

```python
# 新增列（用 SQL 表达式计算）
table.add_columns({"full_price": "price * 1.1"})

# 修改列名/类型
table.alter_columns({"path": "old_name", "rename": "new_name"})

# 删除列
table.drop_columns(["unnecessary_column"])
```

### 5.3 查询构建器 API — 链式调用详解

`table.search()` 返回一个查询构建器，支持链式调用：

```python
results = (
    table.search([1.0, 2.0, 3.0])   # 向量搜索
    .where("price > 100")            # SQL 过滤（默认 prefilter）
    .select(["name", "price"])       # 只返回指定列（减少 I/O）
    .limit(10)                       # 最多返回 10 条
    .offset(5)                       # 跳过前 5 条（分页）
    .distance_type("cosine")         # 距离度量: "l2"(默认) / "cosine" / "dot"
    .with_row_id(True)               # 返回 _rowid 列
    .to_pandas()                     # 执行并转 DataFrame
)
```

#### search() 支持的查询类型

```python
# 向量搜索（传入 list / numpy array）
table.search([1.0, 2.0, 3.0])

# 全文搜索（传入字符串，需先建 FTS 索引）
table.search("hello world", query_type="fts")

# 混合搜索（向量 + 全文）
table.search("query text", query_type="hybrid")

# 不搜索，仅过滤（传入 None）
table.search(None).where("price > 100").to_pandas()
```

#### 输出格式

```python
.to_pandas()   # → pandas.DataFrame
.to_arrow()    # → pyarrow.Table
.to_list()     # → List[dict]
.to_polars()   # → polars.DataFrame
.to_pydantic(MyModel)  # → List[MyModel]
.to_batches()  # → pyarrow.RecordBatchReader（流式读取，大结果集用）
```

#### select() 高级用法 — 动态列

```python
# 返回指定列
table.search(vec).select(["name", "price"]).to_pandas()

# 动态列（类似 SQL 的 SELECT a+b AS total）
table.search(vec).select({"total": "price * quantity", "name": "name"}).to_pandas()
```

#### where() 过滤语法

```python
.where("price > 100")
.where("name = 'iPhone'")
.where("price BETWEEN 100 AND 500")
.where("category IN ('AI', '编程')")
.where("name IS NOT NULL")
.where("price > 100 AND category = 'AI'")
```

### 5.4 索引 API — 加速查询

#### 向量索引（加速向量搜索）

```python
# 默认 IVF_PQ 索引
table.create_index(metric="l2", num_partitions=256, num_sub_vectors=96)

# 指定距离度量
table.create_index(metric="cosine")
```

可用距离度量：`"l2"`（欧几里得）、`"cosine"`（余弦）、`"dot"`（点积）

#### 标量索引（加速 where 过滤）

```python
table.create_scalar_index("price")           # BTree 索引（默认）
table.create_scalar_index("category", index_type="BITMAP")  # 低基数列用 Bitmap
```

#### 全文搜索索引

```python
table.create_fts_index("content")            # 在 content 列建全文索引
table.create_fts_index("content",
                       language="English",
                       stem=True,             # 词干提取
                       lower_case=True,       # 转小写
                       remove_stop_words=True) # 去停用词
```

#### 索引管理

```python
table.list_indices()          # 列出所有索引
table.index_stats("idx_name") # 查看索引统计
table.drop_index("idx_name")  # 删除索引
table.optimize()              # 优化索引+压缩+清理旧版本
```

### 5.5 版本管理 — 类似 Git

LanceDB 每次修改表都会创建新版本，支持时间旅行：

```python
table.version               # 当前版本
table.list_versions()       # 列出所有版本

table.checkout(5)           # 切换到版本 5（只读）
table.checkout_latest()     # 回到最新版本
table.restore(5)            # 把版本 5 恢复为最新版本（覆盖当前）

# 标签（类似 Git tag）
table.tags.create("v1-prod", 10)  # 给版本 10 打标签
table.tags.list()                  # 列出所有标签
table.tags.delete("v1-prod")      # 删除标签
```

### 5.6 表优化 — `optimize()`

类似 PostgreSQL 的 `VACUUM`，合并小文件、清理旧版本、优化索引：

```python
from datetime import timedelta

table.optimize()  # 全自动优化

# 精细控制
table.optimize(
    cleanup_older_than=timedelta(days=7),  # 清理 7 天前的旧版本
    delete_unverified=False                # 安全模式
)
```

### 5.7 内置 Embedding 函数

LanceDB 可以自动管理向量生成，不用手动调用 embedding 模型：

```python
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector

# 使用 Sentence Transformers
model = get_registry().get("sentence-transformers").create(name="all-MiniLM-L6-v2")

class Document(LanceModel):
    text: str = model.SourceField()       # 源文本列
    vector: Vector(384) = model.VectorField()  # 自动生成的向量列

db = lancedb.connect("./my_data")
table = db.create_table("docs", schema=Document)

# 添加数据时自动生成向量！
table.add([{"text": "LanceDB 是一个向量数据库"}])

# 搜索时也自动把文本转向量
results = table.search("向量数据库").limit(5).to_pandas()
```

支持的 Embedding 模型：
- `sentence-transformers`: 本地模型，免费
- `openai`: OpenAI Embeddings（需 API Key）
- `open-clip`: 多模态（文本+图片搜索）

### 5.8 异步 API

LanceDB 提供完整的异步 API，适合高并发场景：

```python
import lancedb
import asyncio

async def main():
    db = await lancedb.connect_async("./my_data")
    table = await db.create_table("my_table", data=[
        {"vector": [1.0, 2.0], "text": "hello"}
    ])

    # 异步查询
    results = await table.search([1.0, 2.0]).limit(5).to_pandas()

    # 异步添加
    await table.add([{"vector": [3.0, 4.0], "text": "world"}])

    # 异步删除
    await table.delete("text = 'hello'")

asyncio.run(main())
```

异步类名对照：
| 同步 | 异步 |
|------|------|
| `lancedb.connect()` | `lancedb.connect_async()` |
| `DBConnection` | `AsyncConnection` |
| `Table` | `AsyncTable` |
| `table.search()` | `table.search()` (返回 AsyncQuery) |

---

## 6. 总结

- LanceDB 支持完整 CRUD，且支持 ACID 事务、版本管理
- 使用体验：熟悉 Python 字典和 Pandas 就能快速上手
- **核心 API 流程**：`connect()` → `create_table()` / `open_table()` → `search()` / `add()` / `update()` / `delete()`
- **查询链式调用**：`search(vec).where(...).select(...).limit(...).to_pandas()`
- **与 MySQL 的关系**：
  - MySQL 擅长精确的结构化数据（用户账户、订单记录）
  - LanceDB 擅长非结构化数据的语义搜索（文本、图像的向量）
  - 最佳实践：简单应用直接用 LanceDB 存向量+元数据；复杂应用中 MySQL 存主数据，LanceDB 存向量索引

参考：[LanceDB Python API 官方文档](https://lancedb.github.io/lancedb/python/python/)
