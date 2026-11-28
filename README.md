# database-columnar-delete-vector-validator

验证列式删除向量、可见性和压缩合并。

## 说明

本项目是一个**纯内存的元数据模拟器**：它不连接任何真实的列式数据库
（不读写 Parquet 文件、不启动 DuckDB/ClickHouse 等引擎、无网络与磁盘 IO），
只用 Python 数据结构复现"删除向量 + 行组版本 + 快照 + 后台压缩"的生命周期，
从而可以确定性地验证可见性规则与压缩安全性。

## 模型与规则

- 删除向量 `DeleteVector` 不可变，且始终绑定到 `(row_group_id, version)`。
- 每次实际新增删除行的删除操作都会把行组版本 +1，新向量绑定到新版本；
  旧向量保持不变，供仍钉住旧版本的快照查询使用。
- 携带 `base_version` 的删除若与行组当前版本不符，会被判定为
  `stale_vector` 冲突并拒绝——防止旧向量误删新行。
- 压缩 `compact()` 丢弃已删除行并把幸存行重排为连续新索引；只要还有
  活跃快照钉住任一源行组，该合并就被记录为 `UnsafeMerge`
  （旧 index 会指向搬迁后的新行）。
- `safe_compaction_range()` 返回当前可安全压缩的行组（未被任何快照钉住）。
- `rollback()` 版本回退会使所有绑定到更新版本的删除向量成为孤儿，
  并记为 `orphaned_by_rollback` 冲突。
- 更新事件建模为"删除旧行 + 追加新行"（列式存储的常见实现）。

## 文件

- `delete_vector_validator.py` — 状态机 `DeleteVectorStateMachine`
  与查询验证器 `QueryValidator`。
- `test_delete_vector_validator.py` — unittest 测试，覆盖压缩竞争、
  重复删除、版本回退、过期向量、快照可见性与更新事件。

## 运行测试

兼容 Python 3.8.2，无第三方依赖：

```bash
python -m unittest
```

## 用法示例

```python
from delete_vector_validator import DeleteVectorStateMachine, QueryValidator

state = DeleteVectorStateMachine()
state.add_row_group("rg1", row_count=5)
state.apply_delete("rg1", [1, 3])          # 版本 1 -> 2
state.take_snapshot("snap1")               # 查询钉住 rg1@2
state.apply_delete("rg1", [2])             # 版本 2 -> 3

validator = QueryValidator(state)
print(validator.visible_rows(snapshot_id="snap1").visible_rows)  # {'rg1': [0, 2, 4]}
print(validator.visible_rows().visible_rows)                     # {'rg1': [0, 4]}

state.compact("rg2", ["rg1"])              # snap1 仍活跃 -> 记为不安全合并
print(validator.report()["unsafe_merges"])
```
