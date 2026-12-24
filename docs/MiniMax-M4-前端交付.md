# MiniMax-M4 前端交付说明

交付日期：2026-12-04（第一轮实现 + 第二轮收尾）
负责范围：`frontend/` 全部文件 + 本文档。后端、数据、训练由 Codex 负责，**未修改** `backend/`、`scripts/`、`tests/`、`data/`。
模型：MiniMax-M4（保持不变）。

---

## 一、文件清单

| 文件 | 状态 | 说明 |
|---|---|---|
| `frontend/index.html` | 已更新 | 结构扩展 + 指南/术语文案更新，保留原有全部功能与视觉骨架 |
| `frontend/app.js` | 已更新 | 交互实现 + 第二轮接入后端增强字段 |
| `frontend/ui.css` | 已更新 | 增量样式，在 `style.css` 之后加载 |
| `frontend/style.css` | **未改动** | 原有样式保持原样 |
| `docs/MiniMax-M4-前端交付.md` | 本文件 | 交付说明 |

`index.html` 中 `<link rel="stylesheet" href="/static/ui.css">` 位于 `style.css` 之后；`backend/app.py` 已把 `frontend/` 挂到 `/static`，无需后端改动。

---

## 二、第二轮收尾：接入 Codex 已实现的 7 项后端增强

对应 `docs/前后端接口约定.md` 的「后端增强接口（已实现）」。以下字段均已对照 `backend/app.py`、`backend/vision.py` 实际代码确认，未臆造。

### 1. 候选参考图与来源链接（`reference_image` / `reference_post_url`）

- 候选卡片下方新增**参考图区块**：缩略图 + 说明「图库训练参考图，可与上传图片比对」+「图片来源 ↗」外链（`reference_post_url` 存在时）。
- **安全 URL 白名单扩展**：`safeURL()` 原来同源只放行 `/examples/`，现放行 `/examples/` 与 `/api/references/{8位-6位-数字}/{行号}`（正则严格匹配）。**仍然拒绝任意 http 外链**；`https:` 外链规则不变（用于角色头像、来源帖子、百科入口）。
- **参考图专用校验** `referenceURL()`：只接受本机同源 `/api/references/...`，即使后端返回 https 外链也不当作参考图渲染。
- **降级路径**：字段缺失（历史图库无 `references.json`）→ 显示「参考图暂不可用，可先对照角色头像」；图片读取失败 → 监听 `error` 事件替换为「参考图读取失败」，不留空白。
- **结构修正**：参考图与链接放在 `<button class="candidate">` **之外**（外层 `.candidate-wrap`），避免在按钮内嵌套 `<a>` 造成非法 HTML 与点击冲突。

### 2. `unknown_reason` 三种无法确认原因

| 值 | 界面标签 | 界面说明 |
|---|---|---|
| `similar_candidates` | 无法确认，候选接近 | 前两名候选特征距离差不足 0.01；**这是未校准的保守启发式保护，不代表开放集识别准确率已经验证** |
| `distance_exceeded` | 无法确认，距离超阈值 | 最相近候选超过判定阈值 |
| `low_classifier_score` | 无法确认，分数偏低 | 分类分数低于未知阈值，且分数未经概率校准 |
| `null` / 未知值 | 无法确认 | 回落到通用说明（不在图库、遮挡、样本不足） |

结果区底部在出现 `similar_candidates` 时追加一次启发式声明；数据页术语表与使用说明页同步写入同一表述，**不声称任何开放集准确率**。

### 3. 详情识别徽标（`recognition_available`）

角色详情弹窗新增徽标「已进入识别图库」/「尚未进入识别图库」，并附一句解释：未进入图库的角色图片识别不会返回，但仍可查看作品、简介与百科入口。

### 4. 版本显示（`gallery_version` / `feature_manifest_sha256`）

- 识别结果概要条新增「图库版本」（取 `/api/recognize` 的 `gallery_version`）。
- 数据页「运行环境」新增「图库版本」与「特征清单摘要」（显示前 12 位，悬停显示完整 sha256）。
- 评估卡改为标注**报告自身**的范围：`划分 / 方式 / 报告图库角色数与参考图数 / 报告图库版本`，并固定说明「只代表这份报告所评估的小规模子集，不能外推为全库识别准确率」；报告的 `open_set_evaluation` 与 `caveat` 原文一并展示；若报告版本与当前发布版本不同，额外显示红色提示（后端已会在不一致时把 `evaluation` 置空，此处为防御性分支）。

### 5. `GET /api/works` 分页

作品表改用 `page=1&limit=<显示条数>`，使用返回的 `total` 显示「共 N 条，当前显示 M 条」；同时兼容数组返回（不带 `page` 时），作品下拉候选仍用不带 `page` 的数组接口。

### 6. 事件 `id`

`/api/events` 渲染时写入 `data-event-id`，便于稳定标识与后续去重。

### 7. `collection` 固定核心字段与 `job` 预算字段

- 任务卡预算优先取 `job.target_images`，其次 `collection.target_images`，最后 `status.target_images`。
- **修正误导文案**：原来只要 `target_reached === false` 就显示「本轮结束时未达到目标图片数」，但暂停状态下该字段同样为 `false`。现在仅在 `state === 'finished_pass'` 时显示达标/未达标；`paused` 改为「任务处于暂停状态，已采集数量保留，可随时继续」。
- 采集记录状态 `collection.state` 单独一行显示（含 `not_started` / `idle` 文案）。

### 8. 去除写死的预算数字

使用说明页原写死的「约 20 万张」改为 `<span id="guide-target">`，由 `/api/status` 的 `target_images` 实时填充；页面中不再有任何写死的统计值。

### 9. 库外角色探测（`/api/status.unknown_evaluation`）

数据页「处理链路」面板下新增「库外角色探测」区块（`#unknown-evaluation`），全部数值取自接口，**不写死任何数字**：

- 非 `null` 时显示：样本量（`queries` 张库外单人图）、库外身份数（`unknown_identities` 位角色）、视觉相似检索误接受率（`gallery_false_accept_rate`）、已训练模型误接受率（`classifier_false_accept_rate`）、所属 `gallery_version`。
- `used_for_training === false` / `used_for_threshold_selection === false` 时显示「这批图片未用于训练，未用于挑选判定阈值」。
- 固定附带边界说明：**「仅小样本探测，不能外推为全库开放集表现；全库开放集尚未验证。」** 并展示报告原文 `caveat`。
- 报告 `gallery_version` 与当前发布版本不一致时显示红色提示（后端已会在不一致时返回 `null`，此处为防御性分支）。
- 为 `null` 时显示：「当前版本尚无可用的未知角色报告。报告只在与当前图库版本一致时展示，下一版图库发布后会重新评估；这不代表项目没有未知角色测试数据。」

**修正了绝对说法**（原表述会与现有探测报告矛盾）：

| 位置 | 原表述 | 现表述 |
|---|---|---|
| 数据页术语表 | 「没有独立的未知角色测试集，因此本项目不提供开放集误接受率数字」 | 「库外角色图片被判定为已知角色的比例。全库开放集表现尚未验证：目前只有小样本库外探测，其结果不能外推到全库；报告只在与当前图库版本一致时展示」 |
| 使用说明「当前能力边界」 | 「没有独立未知角色集时，不提供开放集误识率评估结论」 | 「全库开放集表现尚未验证；已有的小样本库外探测结果不能外推到全库」 |
| 评估卡 `open_set_evaluation` 文案 | 「报告注明没有独立的未知角色查询，因此不提供开放集结论」 | 「这份报告注明没有独立的未知角色查询，因此报告本身不含开放集结论」（限定为该报告自身） |

未改动 `backend/`，未调用终端，未再次探测浏览器工具。

---

## 三、数据审计数字的处理（重要）

已知的审计结果（原始采集数、通过作品对应核对的张数、待复核张数、清洗后张数与角色数、重训进度）**没有在前端写死，也没有展示**，原因是：

- `/api/status` 与 `/api/collection_status.json` 当前不包含审计字段，前端无从获取；
- 这些数字随重训与复核持续变化，写死必然过期。

界面上与采集相关的数字一律取自接口：`collection.images`、`collection.characters_with_images`、`job.images`、`target_images`。**旧版评估报告里的查询数 / 角色数 / Top-1 只是该报告所属图库版本的子集**，界面已按「报告图库 N 位角色 / 图库版本 xxx」的方式标注，不再以「当前能力」的口吻呈现。

---

## 四、验证情况（如实说明）

### 本轮已做的静态核对

1. 逐字段对照后端源码确认新增字段真实存在：
   - `reference_image` / `reference_post_url`：`backend/vision.py:240-244`（仅当 `row < len(self.references)` 时写入，历史图库会缺失）
   - `unknown_reason`：`backend/vision.py:216-237`（`similar_candidates` / `distance_exceeded` / `low_classifier_score` / `None`）
   - `gallery_version`：`backend/vision.py:249`、`backend/app.py:97`
   - `feature_manifest_sha256`：`backend/app.py:98`
   - `recognition_available`（详情）：`backend/app.py:120-125`
   - `works` 分页：`backend/app.py:127-132`
   - 事件 `id`：`backend/app.py:217-221`
   - 参考图路由与版本号正则：`backend/app.py:134-145`（`\d{8}-\d{6}-\d+`），与前端白名单正则一致
   - `unknown_evaluation`：`backend/app.py:80-84,102`（读取 `data/reports/unknown_probe.json`；`feature_manifest_sha256` 或 `gallery_version` 与当前图库不一致时置 `null`；返回前剔除 `results` 字段），字段名与 `docs/前后端接口约定.md` 末尾约定一致
2. 交叉核对 `app.js` 引用的元素 ID 与 `index.html` 定义（含新增 `guide-target`、`unknown-evaluation`），无悬空引用；`state.works`、`shown` 等已废弃变量确认无残留引用。
3. 自查并修正本轮引入的问题：候选结构改为 `.candidate-wrap` 以避免 `<button>` 内嵌 `<a>`；参考图失败降级；暂停态不再误报「未达标」；评估卡不再隐去报告所属版本。

### 未能执行的验证（必须如实告知）

- **本轮没有浏览器实测**。本会话无可用内置浏览器工具，按要求不调用终端、不启动或停止服务，因此**没有**打开 `http://127.0.0.1:8765` 验证参考图加载、徽标渲染、版本显示、分页表格，以及本轮新增的「库外角色探测」区块。Codex 已用真实浏览器验证过更早的版本，但**那之后的前端改动（含库外探测展示）未经浏览器验证**。
- **本轮没有执行 `node --check`**。Codex 已对更早版本跑通；本轮改动（新增 `referenceURL`、`.candidate-wrap` 结构、`renderEvaluation(ev, s)`、`renderUnknownEvaluation(u, s)`、`loadWorks` 分页、模板字符串拼接）只经人工逐段复核，**建议 Codex 再跑一次 `node --check frontend/app.js`**。
- **未验证 CSS 层叠**。`frontend/style.css` 是压缩成超长单行的文件，读取工具会截断超过 2000 字符的行，我无法完整读到原样式。缓解措施：新增样式全部在后加载的 `ui.css`；候选项相关选择器提升到 `.result-panel .candidate` / `.result-panel .candidate-wrap .candidate` 作用域。**仍建议在浏览器确认候选卡片与参考图区块的布局没有与原样式冲突。**
- **未验证真实接口返回**。字段依据源码推断；尤其 `reference_post_url` 可能为 `null`（前端已降级为「未记录来源链接」），`reference_image` 在历史图库版本下可能整体缺失（前端已降级）。

建议验证路径：识别页上传样例 → 查看候选下方参考图与「图片来源」→ 观察无法确认人物的原因文案 → 打开任一角色详情看识别徽标 → 数据页看图库版本 / 特征清单摘要 / 评估卡范围标注 → 作品页切换显示条数。

---

## 五、给 Codex 的后端需求（均为增强，不影响当前前端运行）

上一轮提出的 7 项已全部实现并接入，本轮无阻塞性问题。剩余建议：

1. **审计数据接口（较重要）**
   前端无法展示数据审计结果（原始采集数、通过作品对应核对数、待复核数、清洗后图片数与角色数、重训进度），因为没有任何接口暴露它们。建议在 `/api/status` 增加 `audit` 对象（或新增 `GET /api/audit`），字段随重训更新；前端收到后即可在数据页展示，无需写死。

2. **评估报告 `caveat` 中文化（可选）**
   当前 `caveat` 是英文原文，前端只能原样展示为「报告原文备注」。建议后端同时给出中文 `caveat_zh`。

3. **`reference_post_url` 缺失时的替代信息（可选）**
   部分参考图记录没有 `post_url`，前端只能显示「未记录来源链接」。若记录中有来源站点与帖子 ID，建议补齐。

4. **状态接口补充判定阈值信息（可选）**
   `/api/status` 未返回当前 `distance_threshold` 与 `threshold_origin`，前端只能在识别结果里看到。若希望数据页也显示「当前阈值及其来源」，建议加入。

---

## 六、界面文案中已固化的真实限制

- 建档角色数与可识别图库角色数始终分开显示，顶栏、识别页、数据页三处提示。
- 采集预算一律称为「预算上限」，数值取自接口，不表述为已完成量。
- `distance` 表述为「特征距离，越小越相似，不能换算成正确率」；`classifier_score` 表述为「未校准分数，不是经过验证的识别准确率」。
- 阈值来源区分「上游初始值（未经本地校准）」与「验证集已知角色标定」。
- 独立评估数字固定附带「只代表这份报告所评估的小规模子集」，并显示报告所属图库版本与规模。
- 「候选接近」保护明确写为未校准的保守启发式，不声称开放集准确率。
- 文字检索明确说明是名称 / 别名 / 作品 / 中英外观标签的结构化匹配，不是任意自然语言语义检索。
- 外部站点链接统一说明「搜索入口不代表该站点已有精确匹配」。
- 使用说明页「当前能力边界」包含「全库开放集表现尚未验证；已有的小样本库外探测结果不能外推到全库」。
- 库外角色探测区块固定附带「仅小样本探测，不能外推为全库开放集表现」，并说明这批图片未用于训练、未用于挑选判定阈值。

## 2026-12-05候选作品副标题修复
实际minimax-m4返回完整替换行，优先appearances[0].title，无实际出演时用“关联范围：”标注works[0]，缺省提示及H转义保持。Codex审阅后原样集成；node --check及4项分支/转义检查通过，没有浏览器视觉测试结论。回执data/collaboration/minimax_candidate_appearance_reply.md.receipt.json。

## 2026-12-06候选训练参考数量
实际minimax-m4返回模板行，非负整数reference_count显示训练参考图数量、缺失/非法值不显示并保留H转义；Codex审阅后原样集成。6项Node模板检查通过，已验证服务器静态代码；不包含浏览器视觉结论。
