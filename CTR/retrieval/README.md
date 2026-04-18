## 语义召回
- 向量化：`retrieval/embedder.py` 封装 all-mpnet-base-v2。
- 索引：`retrieval/index_builder.py` 构建 IVF-PQ (`nlist/m/bits/nprobe` 可配)。
- 查询：`retrieval/searcher.py` 批量检索，返回 `[(ad_id, score)]` 列表。

示例：
```bash
python retrieval/index_builder.py --data ./data/processed/items.csv --index ./data/faiss_index --nlist 256 --m 64 --bits 8
```
