# MiniMax-M4 协作审查（Codex 修复后复核）

审查日期：2026-12-04
审查范围：`backend/vision.py`、`backend/artifacts.py`、`scripts/prepare_dataset.py`、`scripts/extract_features.py`、`scripts/pipeline.py`、`scripts/build_index.py`、`scripts/train_gpu.py`、`scripts/evaluate.py`、`backend/jobs.py`、`tests/test_pipeline.py`
审查方式：只读文件，未执行任何命令，未启动采集/训练/服务。行号以本次读取到的实际文件为准。

---

## 一、对 Codex 本轮修复的复核结论

**1）`rank_features` 类别覆盖问题已修复，确认有效。**

`backend/vision.py:97-132` 现在先按 `class_budget = min(budget, max(top_k, budget // 2))` 为每个候选角色保留一张参考图，再用剩余名额按余弦分数补齐，最后对 `best` 按角色取最小 metric 距离。

对用户复现条件（6 类、其中 1 类有 100 张高余弦相似参考图、`top_k=5`、`shortlist=64`）逐步推演：

- `budget = min(128, max(5,64), 104) = 64`，`class_budget = min(64, max(5,32)) = 32`
- 预留循环只会为每个**未出现过**的 `cid` 追加一张，6 个类全部命中后循环自然结束，`selected` = 6（每类一张）
- 补齐循环把 `selected` 填到 64，热门类再占约 58 张
- `best` 以 `cid` 为键取最小距离，`top_k=5` 返回 5 个**不同**角色

结论：原「top64 被同类占满、top_k=5 只返回 1 类」不再出现。`tests/test_pipeline.py:132-147` 覆盖了这一点，并且用 `assert len(x)<=129` 守住了「精排矩阵不随图库规模增长」的约束。**这一条不需要再改。**

**2）`backend/artifacts.py` 的不可变版本化与 gallery 绑定，方向正确。**

- `new_snapshot` / `publish_snapshot` / `snapshot_folder` 让 features、classifier 走 `versions/<时间戳-uuid>` + `current.json` 指针，`write_json` 用唯一临时名 + `os.replace`，Windows 上不会产生半写文件。
- `build_index.py:36,42` 把 `feature_version`、`classifier_version` 写进 gallery meta；`vision.py:173` 用 `self.meta.get('classifier_version','legacy')` 取**绑定版本**而不是当前指针，`tests/test_pipeline.py:180-196` 验证了「已发布图库不会被未绑定的新分类头污染」。
- `extract_features.py` 中断时旧快照保持不变，`tests/test_pipeline.py:150-177` 直接用 `mmap_mode='r'` 读者验证了 Windows 下旧 mmap 内容不被改写。

**3）已复核确认没有问题的项（不必再动）：**

- 固定留出划分：`prepare_dataset.py:143-151` 只从 `s is None` 的**新组**里补 val/test，registry 命中的组保持原划分；新组在后续轮次仍会拿到留出名额，不存在「一旦 train 就永远没有 val/test」的漏洞。
- `train_gpu.py:46` 直接判断 `DATA/'STOP_REQUESTED'`，与 `backend/jobs.py:7` 的 `check_pause()` 是同一个文件，暂停语义一致。
- `evaluate.py:36-37` 的 `group_id` 泄漏检查仍在，测试集不参与训练与阈值选择。

---

## 二、仍然存在的真实问题（5 条）

### 问题 1：`rank_features` 的预留循环在分类器路径下会退化为全量 Python 扫描

- **文件 / 行号**：`backend/vision.py:106-123`（触发点在 `backend/vision.py:195`）
- **触发条件**：`method='classifier'` 时，`recognize` 会对每个候选角色调用
  `rank_features(feature, self.raw[idx], self.norm[idx], self.labels[idx], 1, 32)`。
  这个切片里**只有一个角色**，于是 `budget = min(128, max(1,32), len(idx))`，
  `class_budget = min(budget, max(1, budget // 2))`，当 `len(idx) >= 32` 时 `class_budget = 16`。
  预留循环第一轮就把唯一的 `cid` 放进 `seen`，此后每一次迭代都命中 `if cid not in seen` 的 False 分支，
  `len(selected)` 永远停在 1，**永远达不到 `class_budget`，循环必定走完整个 `order`**。
- **影响**：每次调用都要对「该角色在图库中的全部参考图」做一遍 `str(labels[int(i)])`。按 `top_k=5`、单图最多 20 个人物计算，一次上传最多触发 100 次全切片扫描；热门角色在 20 万张规模下有数千张参考图，这是纯 Python 的线性开销，会直接推高 `evaluate.py --method classifier` 的 p95 耗时和网站多人识别的响应时间。同时 `order = np.argsort(scores)[::-1]`（第 107 行）把原来的 `argpartition` 局部选择换成了全量排序。
- **最小修复**：先取有界候选池，再只在池内做预留与补齐，保持精排矩阵 ≤129 行不变。
  ```python
  K = min(len(scores), max(2 * budget, 256))
  pool = np.argpartition(scores, -K)[-K:]
  order = pool[np.argsort(scores[pool])[::-1]]
  ```
  预留循环加一个「已扫描完池」的退出条件即可，单角色切片会自动只保留 1 张后进入补齐循环。

### 问题 2：分类器路径对每个候选角色都对整张图库标签做一次全量比较

- **文件 / 行号**：`backend/vision.py:193-195`
- **触发条件**：`method='classifier'`，`order = np.argsort(probabilities[n])[::-1][:top_k]` 之后对每个 `k` 执行
  `idx = np.flatnonzero(self.labels == cid)`。`self.labels` 是整张图库的字符串数组。
- **影响**：每次比较都要扫完整个 labels 数组。一次上传 = `top_k(5) × 人物数(最多 20)` = 最多 100 次全量扫描。图库到 20 万行时，单次请求要做约 2000 万次字符串比较，而 `self.labels` 在同一 gallery 版本内是**完全不变**的，这个开销没有任何必要。
- **最小修复**：在 `Gallery.load()`（`backend/vision.py:141-157`）里随版本一起构建一次索引并缓存，例如
  `self.by_character = {cid: np.flatnonzero(labels == cid) for cid in set(labels.tolist())}`，
  然后把第 193 行改成 `idx = self.by_character.get(cid)`。版本切换时随 `self.labels` 一起重建即可。

### 问题 3：暂停落在 `build_index` 与 `evaluate --calibrate` 之间时，会发布一个未标定阈值的图库且没有恢复路径

- **文件 / 行号**：`scripts/pipeline.py:22-28`（`run()`）、`scripts/pipeline.py:39-40`、`scripts/build_index.py:33-34`、`scripts/evaluate.py:64-75`
- **触发条件**：`build_index.py` **完全没有 `check_pause()`**。用户在 `build_index.py` 运行期间（或 `train_gpu.py` 最后一个 epoch 之后）点击 `暂停后台建设.cmd`，`build_index.py` 会照常跑完并把 `current.json` 切到新版本；紧接着 `run('evaluate.py','--split','val','--calibrate')` 在 `pipeline.py:23` 的 `check_pause()` 处抛 `InterruptedError`，整轮以 `paused` 结束。
  恢复时 `pipeline.py:57` 重新执行 `last_publish = count_images()`，下一次 `publish()` 要等再采集 5000 张（`--checkpoint-images`）或整轮结束才会触发。
- **影响**：网站在整个间隔期对外提供的是新图库 + `build_index.py:34` 硬编码的
  `distance_threshold = 0.17847511429108218` / `threshold_origin = 'upstream_unvalidated'`，而不是验证集 95% 分位数标定值。同时 `data/reports/gallery_val.json`、`gallery_test.json` 仍描述**上一个**图库——报告里只有 `feature_manifest_sha256`（`evaluate.py:60`），没有 gallery 版本号，所以任何读报告的地方都发现不了这种错配。
- **最小修复**（两步，都很小）：
  1. 在 `pipeline.main()` 开头加一个幂等的收尾检查：读取 `data/gallery/current.json` 指向的 `meta.json`，若 `threshold_origin == 'upstream_unvalidated'`，先补跑 `evaluate.py --split val --calibrate`、`--split test`、`--split test --method classifier` 再继续采集。标定本身是幂等的，重跑安全。
  2. 在 `evaluate.py` 的 report 里补 `gallery_version=current['version']`，让报告与图库的对应关系可校验。

### 问题 4：pipeline 与 collect / import_local 用的是两把不同的锁，手动采集不会被后台建设互斥

- **文件 / 行号**：`scripts/pipeline.py:49`（`writer_lock('pipeline')`）、`scripts/collect.py:205` 与 `scripts/import_local.py:18`（`writer_lock('collection')`）、`backend/jobs.py:11-21`
- **触发条件**：pipeline 处在 `prepare_dataset` / `extract_features` / `train_gpu` / `build_index` / `evaluate` 任意阶段时，`data/.collection_guard.sqlite3` 是空闲的。此时用户按 README 第 81 行手动跑 `collect.py --work ...`，或用 `import_local.py --csv ...` 导入本地清单，进程会正常拿到 collection 锁并开始写 `data/manifest.jsonl` 和 `data/images/`。README 第 70 行「重复启动的建设或采集进程会被互斥锁拒绝」在这段时间不成立。
- **影响**：两个进程并发 `save('characters', row)`（`collect.py:185`）与 manifest 追加；pipeline 的 `count_images()` / `last_publish` 记账漂移；更直接的后果是 pipeline 下一次 `run('collect.py', ...)` 会因为 collection 锁被占而抛 `RuntimeError('Another collection job is already running')`，整轮建设以 `state='failed'` 中止，而此时图库已经发布过。
- **最小修复**：pipeline 给自己的子进程加一个环境标记（例如 `run()` 里 `env['ANIMELENS_PIPELINE_PID']=str(os.getpid())`），`collect.py` / `import_local.py` 在 `writer_lock('collection')` 之前，若该环境变量不存在，就先探测 pipeline 锁（对 `data/.pipeline_guard.sqlite3` 做一次 `BEGIN IMMEDIATE` 后立即 `ROLLBACK`，被占则抛错）。这样手动采集会被拒绝，pipeline 自己的子进程不受影响。

### 问题 5：`train_gpu.py` 把整份训练特征从 mmap 一次性拉进内存并复制三份

- **文件 / 行号**：`scripts/train_gpu.py:24`、`scripts/train_gpu.py:29-31`
- **触发条件**：`vectors = np.load(folder/'vectors.npy', mmap_mode='r')` 之后，第 29 行
  `np.asarray(vectors[tr])` 用**花式索引**从 memmap 取全部训练行——这会生成一份完整副本（不是视图），
  紧接着 `normalize_features(...)` 再复制一份，`(train_x-mean)/std` 又复制一份。
- **影响**：20 万行 × 768 × 4 字节 ≈ 614 MB，单是 `train_x` 链路峰值就约 1.8 GB，再叠加 `pin_memory=True`（第 36 行）的 pinned 副本和 CUDA 上下文，在 8 GB 显存 / 8 GB 内存的 RTX 5070 Laptop 上会直接 OOM。这不是「全量尚未完成」这类阶段限制，而是训练脚本的内存模型在 20 万规模下必然失效。
- **最小修复**：用两遍流式处理代替整体复制——第一遍按 8192 行分块从 memmap 读、归一化后累加 `sum` / `sumsq` / `count` 求 `mean`、`std`；第二遍用一个 `Dataset`（`__getitem__` 里按索引从 memmap 读单行并即时归一化/标准化）配合现有 `DataLoader`，把 `TensorDataset` 换掉。这样常驻内存降到分块大小，训练数值完全不变。

---

## 三、说明

- 以上 5 条均为可复现的代码级问题，未包含任何「全量 20 万张尚未采集」「覆盖不完整」「无开放集评估」等已公开的阶段限制。
- 问题 1、2 在当前 6 角色 / 159 张训练图的规模下症状轻微，但会在角色参考图数量增长后立刻放大；问题 3、4 与暂停恢复和数据完整性直接相关；问题 5 只在全量规模下触发。
- 本次审查未修改任何源文件，仅新增本文件。
