# 旅游领域智能客服系统 — 架构大纲（v4：沿用上个项目技术路线）

> 项目路径：`E:\projects\travel_customer_service`
> 参考项目：`E:\konwledge_base_1015`（知识库问答：LangGraph + BGE-M3 稠/稀疏向量 + Milvus 混合检索 + HyDE + Web MCP + RRF + DashScope Rerank + MongoDB 历史 + MinIO + VL 图片摘要 + SSE + FastAPI 两页面）
> 功能范围：知识咨询（RAG，带引用/拒答/图片）+ 陪聊 + 转人工；两个页面（文件导入解析页、客服会话页）；不做槽位收集和业务办理。

---

## 0. 项目需求（此前沟通已确认）

| 类别 | 要求 | 本方案的落实位置 |
|---|---|---|
| 原始任务 | 实现旅游领域智能客服系统；业务接口使用 `travel-data`；交付时能启动后端服务；完成方式不限；最终提交不含依赖的代码 + 测试截图 | 单服务 `uvicorn main:app` 启动；`.gitignore` 排除依赖/密钥/数据；`docs/screenshots/` 放截图；`travel-data` 因后续范围简化已移除业务办理，当前不调用，仅保留说明 |
| 功能范围（简化后） | 只保留：**知识咨询（RAG 问答）+ 陪聊 + 转人工**；不做填槽追问；不做预订、查订单、改单、退订退款等业务办理 | 检索图 `kb_qa` 分支 + `i_node_chitchat` + `h_node_handoff`；无槽位 Schema、无确认单、无订单接口 |
| 知识问答 | 交通、景点、线路、美食、酒店资料的检索增强问答，支持**引用来源**与**拒答** | 导入切分带元数据；检索带 `[1][2]` 引用与 `citations`；低分/材料不足/超范围走拒答模板 + 转人工选项 |
| 意图（简化） | 识别咨询、陪聊、转人工、投诉、其他；**不抽槽位** | `a_node_route_and_entity` 轻量路由：`kb_qa / chitchat / human / complaint / other` |
| 多轮对话 | 维护会话上下文、追问改写（指代消解）；会话可恢复（断点续问）；不做槽位追问/缺失澄清 | MongoDB `chat_message` 存历史，`a_node` 结合最近 10 条改写问题；`GET /api/history/{session_id}` 恢复历史 |
| 人工转接 | 情绪升级、投诉、规则无法处理、用户主动要求时转人工，并向人工客服转交上下文（摘要 + 完整对话） | `h_node_handoff` 触发规则 + `handoff_tickets` 工单（摘要 + transcript + 状态流转）；坐席通过接口接单/回复/关闭 |
| 导入模块 | 导入用户提供的文档（Word、PDF、MD 等），通过 **MinerU 在线方式**统一转换为 Markdown，再进行数据切分和向量化 | `import_processor`：`a_node_entry → b_node_doc_to_md(MinerU在线) → c_node_md_img → d_node_document_split → e_node_entity_recognition → f_node_bge_embedding → g_node_import_milvus` |
| 检索模块 | 理解客户的问题，在数据库中进行向量化对比，生成答案 | `query_processor`：路由/实体确认/改写 → 混合检索 + HyDE + Web MCP → RRF → 重排 → 带引用生成 |
| 两个页面 | 页面一：用户上传文件、解析文件（导入页）；页面二：客服的会话页面 | `web/page/upload.html`（`/`）、`web/page/chat.html`（`/chat`）；人工坐席不单独做页面，通过 `/api/handoffs/*` 接口（Swagger）操作 |
| 保留项 | 图片处理（VL 摘要 + MinIO + 回答中展示图片）、百炼 WebSearch MCP 保留 | `c_node_md_img`、`d_node_web_search_mcp` + 回答【图片】区块 |
| 技术路线 | 沿用上个项目 `E:\konwledge_base_1015`：LangGraph、BGE-M3 稠/稀疏向量、Milvus 混合检索、HyDE、RRF、DashScope Rerank、MongoDB、MinIO、SSE、FastAPI；复用旧项目 `.env`（真实 Key + `192.168.10.150` 服务） | 见第 1、3、4 节 |

---

## 1. 沿用上个项目的技术与改造点

| 上个项目的做法 | 新项目沿用方式 | 旅游客服场景的改造 |
|---|---|---|
| LangGraph 状态图 + `BaseNode` 节点类 + `main_graph.py` | 导入、检索两条管线完整沿用 | 检索图增加路由分支：`kb_qa / chitchat / human / complaint / other` |
| MinerU 在线 API（`file-urls/batch` → PUT 上传 → 轮询 → 下载 zip → 解压 `full.md`） | `b_node` 继续用同一套在线流程 | 入口支持 `pdf / docx / doc / pptx / xlsx / txt / md / 图片`，非 md 统一走 MinerU |
| MD 图片处理：VL 模型生成摘要 + 上传 MinIO + 替换为 `![摘要](url)` | 原样沿用（`c_node_md_img`） | VL 模型用 `VL_MODEL=qwen3-vl-plus`；回答中继续支持【图片】区块 |
| 标题切分 + `RecursiveCharacterTextSplitter` 长切 + 短块合并 | 原样沿用（`d_node_document_split`） | 切片元数据加 `category / city`，便于旅游资料分类 |
| 商品名识别（`item_name`）+ `kb_item_names` 集合 + 查询时实体对齐（高置信确认 / 中置信反问选项 / 无命中拒答） | 改为**旅游实体识别**（景点/线路/酒店/交通/美食/政策主题） + `kb_entities` 集合 | 无实体时**不再直接拒答**，改为不带过滤条件的全局检索（旅游政策/通用问题很常见） |
| BGE-M3 本地稠密 + 稀疏向量（`BGEM3EmbeddingFunction`，1024 维 dense + sparse） | 原样沿用 | 修正维度配置为 1024（旧 `.env` 的 `EMBEDDING_DIM=1536` 与代码矛盾） |
| Milvus 混合检索（dense COSINE + sparse IP，`WeightedRanker(0.8, 0.2)`，`norm_score=True`） | 原样沿用 | 有实体时按实体过滤；无实体时全局检索；支持按 `category/city` 过滤（可选） |
| 三路召回：常规混合检索 + HyDE + 百炼 WebSearch MCP | 保留三路，Web 搜索做成开关 `WEB_SEARCH_ENABLED`（失败自动跳过） | HyDE 用于模糊/口语化问题；Web 用于补充时效性信息（来源标 `web` + URL） |
| RRF 融合 + DashScope `qwen3-rerank` 重排 + 断崖截断 | 原样沿用 | 增加最低相关度阈值，低于阈值视为无证据 → 拒答并给转人工选项 |
| 答案生成 Prompt（参考内容 + 历史 + 商品名 + 问题） | 沿用结构 | 要求 `[1][2]` 引用编号；材料不足明确说明；上下文改为旅游资料；保留【图片】区块 |
| MongoDB `chat_message` 存历史（session_id/role/text/rewritten_query/item_names/image_urls/ts） | 原样沿用 | 增加 `intent`、`citations` 字段；新增 `handoff_tickets` 集合 |
| MinIO 存原文件与图片 | 原样沿用 | 桶沿用 `knowledge-base`，目录改为 `travel_files/`、`images/` |
| SSE 队列 + `BackgroundTasks` + `task_utils` 节点级进度 | 原样沿用 | 导入页按节点显示进度（转 MD → 图片理解 → 切分 → 实体识别 → 向量化 → 入库） |
| 两个独立 FastAPI 服务（8000 导入 / 8001 查询）+ 两张 HTML | **合并为一个 FastAPI 服务（8000）**，挂两个页面与全部路由 | 新增陪聊节点、转人工节点与工单接口 |
| LangChain `ChatOpenAI` 走 DashScope 兼容接口 | 原样沿用 | `json_mode=True` 用于实体抽取/路由；流式 `ai.stream()` 用于回答 |
| 配置分层（`config/*.py` + `.env`）+ `utils/*` 工具模块 | 原样沿用 | 增加 `app_config`（路径、开关、阈值）与工单相关配置 |

> 配置提醒：上个项目的 `.env` 里有真实可用的 `OPENAI_API_KEY`、`VL_MODEL=qwen3-vl-plus`、`TEXT_RERANK_MODEL=qwen3-rerank`、`TEXT_RERANK_INSTRUCT`、正确的 `BGE_M3_PATH`，且 Milvus/MongoDB/MinIO 指向 `192.168.10.150`（当前实测 19530 / 27017 / 9000 端口均可达）；新项目当前的 `.env` 是旧版本（Key 为占位符、地址写的是 localhost、BGE 路径不对、缺少 rerank 项）。实现时应以旧项目 `.env` 为准同步，并补上新增配置。

---

## 2. 总体架构

```
┌──────────────────────────── 前端两个页面（web/page）─────────────────────────────┐
│  upload.html 文件导入解析页（/）              chat.html 客服会话页（/chat）          │
└────────────────────────────────┬────────────────────────────────────────────────┘
┌────────────────────────────────▼────────────────────────────────────────────────┐
│                      FastAPI 单服务（web/api，端口 8000）                          │
│  import_service：上传 / 任务节点进度 / 文档列表    query_service：对话(SSE)/历史/转人工 │
└────────────────────────────────┬────────────────────────────────────────────────┘
                ┌────────────────┴────────────────┐
┌───────────────▼─────────────────┐  ┌──────────────▼──────────────────────────────┐
│ 导入管线 processor/import_processor │  │ 检索管线 processor/query_processor            │
│ LangGraph：                      │  │ LangGraph：                                   │
│ a 入口校验/路由                   │  │ a 路由 + 实体确认 + 追问改写                   │
│ b MinerU 在线转 Markdown          │  │   ├─ kb_qa  → b 向量检索 ┐                    │
│ c MD 图片 VL 摘要 + MinIO         │  │   │            c HyDE 检索 ├→ e RRF → f 重排    │
│ d 标题切分 + 长切/短合             │  │   │            d Web MCP  ┘        → g 答案生成  │
│ e 旅游实体识别 → kb_entities       │  │   ├─ chitchat → i 陪聊节点 → g 收尾            │
│ f BGE-M3 稠密+稀疏向量化          │  │   ├─ human/complaint → h 转人工节点 → g 收尾   │
│ g 写入 Milvus kb_chunks（幂等）    │  │   └─ 直接答案(实体反问选项) → g 收尾            │
└───────────────┬─────────────────┘  └──────────────┬──────────────────────────────┘
┌───────────────▼───────────────────────────────────▼──────────────────────────────┐
│ 基础设施（utils + config）                                                         │
│ MinerU 在线 API │ BGE-M3 本地模型 │ DashScope LLM/VL/Rerank │ 百炼 WebSearch MCP    │
│ Milvus(混合检索) │ MongoDB(历史/工单) │ MinIO(文件/图片) │ 本地目录(DATA_BASED_ROOT_DIR)│
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 导入模块（processor/import_processor）

**流程**：`a_node_entry → (条件) → b_node_doc_to_md → c_node_md_img → d_node_document_split → e_node_entity_recognition → f_node_bge_embedding → g_node_import_milvus`

| 节点 | 沿用自旧项目 | 旅游化改造与要点 |
|---|---|---|
| `a_node_entry` | 入口校验 | 支持 `.md` 直通、`.txt` 包装、`.pdf/.docx/.doc/.pptx/.xlsx/.png/.jpg` 走 MinerU；`file_dir` 从 `DATA_BASED_ROOT_DIR` 读取（不再写死 `E:\output`）；写入 `task_id / file_title / file_type` |
| `b_node_doc_to_md` | `b_node_pdf_to_md` 的 MinerU 在线流程：`POST {MINERU_BASE_URL}/file-urls/batch` 取上传 URL 与 `batch_id` → `PUT` 上传文件 → 轮询 `GET /extract-results/batch/{batch_id}`（3s 间隔，300s 超时）→ 下载 `full_zip_url` → 解压 → 取 `full.md` 重命名为 `{file_title}.md` | 所有非 md 格式复用同一流程；解压后查找 md 用 `rglob("*.md")` 兜底（MinerU 结果可能在子目录）；失败抛 `FileProcessingError` 并把错误写回任务状态 |
| `c_node_md_img` | MD 图片处理：扫描 `images/` 下被引用的图片 → 取前后文 → VL 模型生成中文摘要 → 上传 MinIO → 替换为 `![摘要](url)` | 沿用；限流队列逻辑保留；图片目录按 `{MINIO_IMG_DIR}/{file_title}` 清理重建 |
| `d_node_document_split` | 标题层级初切（忽略代码块内 `#`）→ 无标题兜底整篇 → 超长用 `RecursiveCharacterTextSplitter`（2000 字，overlap 10，中文标点分隔）→ 短块同父标题合并（<500 字） | 切片字段：`title / parent_title / part / content / file_title / category / city / entity_name`；切分结果备份 JSON 便于排查 |
| `e_node_entity_recognition` | `e_node_item_name_recognition`：取前 3 个切片（≤2500 字）让 LLM 识别名称 → 写实体集合（稠密+稀疏向量）→ 回填到所有切片 | 改名 `NodeEntityRecognition`：Prompt 改为识别**旅游实体/主题**（如「西湖景区」「三亚五日游」「高铁退票规则」）并输出 `entity_name / category(transport/attraction/route/food/hotel/policy) / city`；集合改为 `ENTITY_NAME_COLLECTION=kb_entities`；按 `entity_name` 幂等覆盖 |
| `f_node_bge_embedding` | BGE-M3 批量生成 dense + sparse，输入为 `f"{entity_name}\n{content}"` | 沿用；batch_size 按 4GB 显存控制在 3~5；修正 `EMBEDDING_DIM=1024` |
| `g_node_import_milvus` | 建 `kb_chunks` 集合（dense FLOAT_VECTOR 1024 COSINE + sparse SPARSE_FLOAT_VECTOR IP），按 `file_title` 删除旧数据后批量插入，回写 `chunk_id` | schema 增加 `category / city` 字段；其余沿用 |

**任务进度**：`task_utils` 记录每个节点 running/done 列表；上传页轮询 `GET /api/status/{task_id}`，展示步骤：`上传文件 → 文档转 MD → 图片理解 → 文档切分 → 实体识别 → 向量化 → 入库`。

---

## 4. 检索模块（processor/query_processor）

**流程**：
```
START → a_node_route_and_entity
          ├─ 预设答案(实体有歧义/反问选项) ───────────────┐
          ├─ chitchat → i_node_chitchat ──────────────────┤
          ├─ human/complaint → h_node_handoff ────────────┼→ g_node_answer
          └─ kb_qa/other → [b_node_search_embedding]      │
                           [c_node_search_hyde]      → e_node_rrf → f_node_rerank ┘
                           [d_node_web_search_mcp]（并行）
```

| 节点 | 沿用自旧项目 | 旅游化改造与要点 |
|---|---|---|
| `a_node_route_and_entity` | `a_node_item_name_confirm`：读 Mongo 最近 10 条历史 → 存用户消息 → LLM(json_mode) 抽取 `item_names` + `rewritten_query` → 实体集合向量对齐（≥0.8 确认；0.6~0.8 出选项反问；无命中给提示） | 改名并扩展：LLM 输出 `{intent, sentiment, entities, rewritten_query}`；`intent ∈ kb_qa/chitchat/human/complaint/other`（含关键词规则兜底）；**有实体**→对齐后走过滤检索；**中置信**→反问选项（「您是想咨询以下哪项：…」）；**无实体**→不拒答，走无过滤全局检索；`human/complaint` → 转人工分支；`chitchat` → 陪聊分支；同时落库用户消息（带 intent） |
| `b_node_search_embedding` | 常规混合检索：问题向量化 → Milvus `hybrid_search`（dense COSINE + sparse IP，WeightedRanker 0.8/0.2）→ 返回 `{chunk_id, content, item_name}` | 有确认实体时 `expr=entity_name in [...]`；无实体时不过滤；返回字段增加 `title / parent_title / file_title / category / score`；`limit` 默认 10（可配） |
| `c_node_search_hyde` | HyDE：LLM 按 `HYDE_PROMPT` 生成 ≤300 字假设答案 → `rewritten_query + hyde_doc` 向量化 → 混合检索 | 沿用；Prompt 改为旅游领域；与 b 节点并行 |
| `d_node_web_search_mcp` | 百炼 WebSearch MCP（`bailian_web_search`，count=5，timeout 10，重试 3 次）→ `[{title,url,snippet}]` | 加开关 `WEB_SEARCH_ENABLED`（默认开，调用失败只记日志返回空，不阻塞）；`MCP_DASHSCOPE_BASE_URL` 用旧 `.env` 的 MCP 地址 |
| `e_node_rrf` | RRF 融合（b + c 两路，k=60，取前 5；旧代码 d 的 web 结果未进 RRF，直接进 rerank） | 沿用；可把 web 结果按权重并入或保持旧做法（进入 rerank 一起打分） |
| `f_node_rerank` | 合并本地切片（source=local）与 web 结果（source=web）→ DashScope `TextReRank`（`qwen3-rerank` + instruct）打分 → 降序 → 断崖截断（3~10 名之间，分差≥0.5 或相对差≥25% 截断） | 增加最低分阈值 `RERANK_MIN_SCORE`（可配）；空结果直接跳过 |
| `g_node_answer` | `g_node_answer_output`：有预设答案则直接流式输出；否则组装 `ANSWER_PROMPT`（参考内容[1..n] + 历史 + 商品名 + 问题，上下文预算 12000 字）→ `ai.stream` 推 SSE delta → 提取图片 URL → 存 Mongo → 推 FINAL | Prompt 旅游化 + 强制 `[1][2]` 引用 + 证据不足拒答话术 + 保留【图片】区块；返回 `citations`（index/title/chunk_id/source/url/score）；无文档或最高分低于阈值 → 拒答模板 + 转人工提示；保存消息带 `citations`；连续拒答计数触发转人工建议 |
| `i_node_chitchat`（新增） | — | 旅游助手人设 Prompt（沿用 `get_llm_client` 流式输出到 SSE）；不挂知识库、不产生引用；LLM 不可用 → 规则模板（问候/感谢/告别/默认引导） |
| `h_node_handoff`（新增） | — | 触发条件：路由 `human/complaint`、连续拒答 ≥2 次、负面情绪、调用服务连续失败；创建 `handoff_tickets` 工单（原因/优先级/摘要/transcript），LLM 生成转接摘要，流式输出安抚 + 工单号 + 排队信息；更新会话状态 `waiting_human` |

**引用编号**：`g_node_answer` 把每个参考块格式化为 `[1] [title=...] [chunk_id=...] [source=local|web] [url=...] [score=...]\n内容`，Prompt 要求句末标 `[n]`；`citations` 与编号一一对应，前端展示来源卡片（本地文档 + 图片，或网页链接）。若模型引用了不存在的编号，做引用校验/剔除。

---

## 5. 陪聊与人工转接

### 5.1 陪聊
- 触发：`a_node` 路由为 `chitchat`（问候、感谢、告别、闲聊、情绪陪伴）。
- 处理：`i_node_chitchat` 用 `qwen-flash` + 旅游助手人设流式生成；引导用户提问旅游问题；不编造票价/开放时间/订单信息；检测到持续负面情绪时在回复中附带转人工建议（由后续轮次转入 `h_node`）。

### 5.2 人工转接
- **触发**：用户消息含「转人工/人工客服/真人」或点页面按钮；投诉类；负面情绪升级；连续拒答 ≥2 次；依赖服务异常。
- **MongoDB `handoff_tickets`**：`ticket_id, session_id, reason, priority(high/normal), status(queued/accepted/closed), summary, transcript[], assigned_agent, resolution, created_at, accepted_at, closed_at`。
- **流程**：`h_node_handoff` 建工单 + LLM 摘要（用户关注话题、引用来源、情绪、拒答次数、建议下一步）→ 会话状态 `waiting_human` → 页面显示工单号/排队 → 坐席通过接口接单、回复、关闭（`/api/handoffs/*`，Swagger 演示）→ 坐席回复写入 `chat_message`（role=agent）→ 会话页轮询历史显示 → 可交还机器人。
- **兜底**：超时未接单保持排队提示，支持留言。

---

## 6. 前端两个页面（沿用旧页面改造）

| 页面 | 来源 | 改造内容 |
|---|---|---|
| `web/page/upload.html`（`/`） | 旧 `import.html` | 标题改为旅游知识库导入；`accept` 扩展为 `.pdf,.docx,.doc,.pptx,.xlsx,.md,.txt,.png,.jpg,.jpeg`；保留拖拽/多文件/上传进度/任务日志；每个文件展示节点进度（上传 → 转 MD → 图片理解 → 切分 → 实体识别 → 向量化 → 入库）；增加文档列表（可选：检索测试框 `/api/kb/search`） |
| `web/page/chat.html`（`/chat`） | 旧 `chat.html` | 标题/欢迎语改为旅游客服；保留流式开关、SSE 渲染、清空对话、历史加载（Mongo）、图片展示（沿用【图片】解析）；新增：引用来源卡片（citations）、拒答样式、顶部「转人工」按钮与工单状态卡片、坐席回复显示；两页顶部互相导航 |

---

## 7. API 设计（单一 FastAPI 服务）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 文件导入解析页 `upload.html` |
| GET | `/chat` | 客服会话页 `chat.html` |
| GET | `/health` | 服务与依赖状态（Milvus/Mongo/MinIO/MinerU/BGE 可用性） |
| POST | `/api/upload` | 多文件上传（multipart），返回 `task_ids` |
| GET | `/api/status/{task_id}` | 任务状态：`done_list / running_list / status(error)` |
| GET | `/api/kb/search`（POST） | 检索调试：不生成，只看命中块与分数（可选） |
| POST | `/api/chat` | 请求 `{query, session_id, stream}`；流式时后台运行图 + SSE，非流式返回 answer/citations |
| GET | `/api/stream/{session_id}` | SSE：`delta` / `final`（answer、citations、image_urls、handoff）/ `error` |
| GET / DELETE | `/api/history/{session_id}` | 读取/清空会话历史（MongoDB） |
| POST | `/api/sessions/{session_id}/handoff` | 页面按钮触发转人工 |
| GET | `/api/handoffs` | 工单列表 |
| POST | `/api/handoffs/{ticket_id}/accept` | 坐席接单 |
| POST | `/api/handoffs/{ticket_id}/messages` | 坐席回复（写入会话历史，推 SSE 或轮询可见） |
| POST | `/api/handoffs/{ticket_id}/close` | 关闭工单（处理结果，可选交还机器人） |

---

## 8. 存储设计

| 存储 | 内容 | 关键配置 |
|---|---|---|
| Milvus `kb_chunks` | 切片：`content, title, parent_title, file_title, part, entity_name, category, city, dense_vector(1024, COSINE), sparse_vector(IP)` | `MILVUS_URL`、`CHUNKS_COLLECTION` |
| Milvus `kb_entities` | 旅游实体：`entity_name, category, city, file_title, dense_vector, sparse_vector` | `ENTITY_NAME_COLLECTION`（旧 `ITEM_NAME_COLLECTION` 改名） |
| MongoDB `chat_message` | `session_id, role(user/assistant/agent), text, intent, rewritten_query, entities, citations, image_urls, ts`；索引 `(session_id, ts)` | `MONGO_URL`、`MONGO_DB_NAME` |
| MongoDB `handoff_tickets` | 工单与转接摘要、transcript | 同上 |
| MinIO `knowledge-base` | 原文件 `travel_files/YYYYMMDDHHMMSS/文件名`；图片 `{MINIO_IMG_DIR}/{file_title}/xxx.png` | `MINIO_*` |
| 本地目录 | `DATA_BASED_ROOT_DIR/YYYYMMDD/{task_id}/`：原文件、MinerU 解压结果、MD、chunks JSON 备份 | `DATA_BASED_ROOT_DIR=./data` |

---

## 9. 目录结构（按上个项目风格，待确认后同步到实际目录）

```
travel_customer_service/
├─ config/                           # 沿用 config/*.py 风格
│  ├─ lm_config.py                   #   LLM / VL 模型（DashScope 兼容）
│  ├─ embedding_config.py            #   BGE-M3 本地路径/设备/fp16
│  ├─ milvus_config.py               #   Milvus 地址、kb_chunks、kb_entities
│  ├─ minio_config.py                #   MinIO 连接、桶、图片目录
│  ├─ mineru_config.py               #   MinerU 在线 API
│  ├─ reranker_config.py             #   DashScope TextReRank（qwen3-rerank）
│  ├─ mcp_config.py                  #   百炼 WebSearch MCP（旧 bailian_mcp_config）
│  └─ app_config.py                  #   路径、开关、阈值（新增）
├─ processor/
│  ├─ import_processor/
│  │  ├─ base.py  state.py  exceptions.py  import_config.py  main_graph.py
│  │  └─ node/
│  │     ├─ a_node_entry.py
│  │     ├─ b_node_doc_to_md.py              # MinerU 在线统一转 MD
│  │     ├─ c_node_md_img.py                 # VL 图片摘要 + MinIO
│  │     ├─ d_node_document_split.py         # 标题切分 + 长切 + 短合
│  │     ├─ e_node_entity_recognition.py     # 旅游实体识别 → kb_entities
│  │     ├─ f_node_bge_embedding.py          # BGE-M3 dense+sparse
│  │     └─ g_node_import_milvus.py          # 写入 kb_chunks（幂等）
│  └─ query_processor/
│     ├─ base.py  state.py  main_graph.py
│     ├─ prompt/
│     │  ├─ query_route.py                   # 路由 + 实体抽取 + 改写
│     │  ├─ entity_recognition.py            # 导入用实体识别
│     │  ├─ hyde.py
│     │  ├─ answer.py                        # 带引用 + 图片 + 拒答
│     │  ├─ chitchat.py
│     │  └─ handoff_summary.py
│     └─ node/
│        ├─ a_node_route_and_entity.py
│        ├─ b_node_search_embedding.py
│        ├─ c_node_search_hyde.py
│        ├─ d_node_web_search_mcp.py
│        ├─ e_node_rrf.py
│        ├─ f_node_rerank.py
│        ├─ g_node_answer.py
│        ├─ h_node_handoff.py                # 新增：转人工工单
│        └─ i_node_chitchat.py               # 新增：陪聊
├─ utils/                            # 沿用旧 utils
│  ├─ embedding_utils.py             #   BGEM3EmbeddingFunction 稠/稀疏
│  ├─ llm_utils.py                   #   ChatOpenAI 单例（支持 json_mode）
│  ├─ milvus_utils.py                #   混合检索请求/WeightedRanker/转义
│  ├─ reranker_http_utils.py         #   DashScope TextReRank
│  ├─ minio_utils.py                 #   客户端/桶策略
│  ├─ mineru_utils.py                #   MinerU 在线上传/轮询/下载（新增）
│  ├─ mongo_history_utils.py         #   历史读写（新增 intent/citations）
│  ├─ mongo_handoff_utils.py         #   工单读写（新增）
│  ├─ sse_utils.py                   #   SSE 队列
│  ├─ task_utils.py                  #   节点级任务进度
│  ├─ json_format_utils.py
│  └─ logger.py
├─ web/
│  ├─ api/
│  │  ├─ import_service.py           # 上传/状态/文档
│  │  └─ query_service.py            # 对话/SSE/历史/转人工/工单
│  └─ page/
│     ├─ upload.html                 # 页面一：文件导入解析页
│     └─ chat.html                   # 页面二：客服会话页
├─ tests/                            # 单元 + 接口 + 端到端
├─ scripts/                          # init/check_env/smoke_test
├─ seeds/                            # 示例旅游知识文档（md）
├─ data/                             # DATA_BASED_ROOT_DIR 运行目录（gitignore）
├─ docs/                             # ARCHITECTURE.md / PROJECT_TREE.md / screenshots/
├─ main.py                           # 单服务入口：uvicorn，挂载两页面 + 路由
├─ .env  .env.example  .gitignore  requirements.txt  README.md
```

---

## 10. 启动、测试与交付

### 启动
```bash
cd E:\projects\travel_customer_service
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
# .env 以旧项目 .env 为基础同步（真实 Key、192.168.10.150 的 Milvus/Mongo/MinIO、BGE 路径、rerank、MCP）
uvicorn main:app --host 0.0.0.0 --port 8000
# 文件导入页 http://localhost:8000/   客服会话页 /chat   Swagger /docs   /health
```
启动前检查：MinerU 在线 API 可达、BGE-M3 本地模型可加载（CUDA fp16，4GB 显存）、Milvus/Mongo/MinIO（192.168.10.150）可达。`/health` 返回各依赖状态，缺项时给出明确提示。

### 依赖（requirements.txt 方向）
`fastapi uvicorn python-multipart python-dotenv requests pymilvus[model] FlagEmbedding torch langgraph langchain-openai langchain-text-splitters dashscope pymongo minio openai`（版本实现时锁定）。

### 测试与截图
- 单元：切分（标题/长切/短合）、实体识别与对齐（高/中/低分）、路由规则、RRF、断崖截断、引用编号校验、转人工触发规则、MinerU 响应解析（mock）。
- 接口/端到端：上传 md → 节点进度到完成 → Milvus 可检索；上传 PDF（MinerU 真实调用或 mock）全流程；知识问答带引用；无实体全局检索；超范围拒答；多轮追问（历史+指代改写）；陪聊；转人工→工单→坐席接单回复；历史读取与清空。
- 截图：① 启动日志 + `/health`；② Swagger；③ 导入页上传与节点进度；④ 会话页带引用问答（含来源卡片）；⑤ 拒答；⑥ 多轮追问；⑦ 陪聊；⑧ 转人工工单与坐席回复；⑨ `pytest` 全绿。
- 交付：`.gitignore` 排除 `.venv/ .env data/ __pycache__/ .pytest_cache/ models/ *.db`；README 写清启动步骤与配置说明。

---

## 11. 从旧项目移植时需要修正的问题

1. `a_node_entry` 中 `file_dir` 写死 `E:\output` → 改为读取 `DATA_BASED_ROOT_DIR`（默认 `./data`）。
2. `b_node_pdf_to_md` 只处理 `.pdf`；解压后仅取根目录 `full.md` → 支持多格式，并用 `rglob("*.md")` 查找。
3. `e_node_item_name_recognition` 中 `context` 变量在循环内有未初始化风险 → 重构并清理调试代码。
4. 旧 `.env` `EMBEDDING_DIM=1536` 与 BGE-M3 实际 1024 维、集合 schema 硬编码 1024 不一致 → 统一为 1024。
5. 旧项目 `a_node` 无实体直接拒答 → 旅游场景改为无过滤全局检索。
6. `HistoryMongoTool` 在模块导入时即连接 MongoDB 且失败抛异常 → 改为懒加载/带重试，避免服务起不来。
7. 旧项目两个 FastAPI 服务（8000/8001）→ 合并为单服务，端口统一 8000。
8. 旧页面中的「掌柜智库/商品/产品」文案 → 全部替换为旅游客服文案，并接入两页导航、引用卡片、转人工。
9. `c_node_md_img` 中 MinIO URL 拼接为 `http://{endpoint}/{bucket}/{object}` → 与旧 `.env` 的 endpoint 格式保持一致，上传图片时兼容 png/jpg/webp。
10. 旧 `.env` 的 `MCP_DASHSCOPE_BASE_URL` 与当前 `.env` 不同（旧为 `.../mcp` streamable http 地址）→ 采用旧项目地址并实测。

---

## 12. 待确认

1. 直接复用上个项目的 `192.168.10.150` Milvus / MongoDB / MinIO 和 `.env` 里的真实 DashScope Key（实测端口可达），可以吗？集合名用新的 `kb_entities`，`kb_chunks` 沿用同名（若旧数据还在，会按 `file_title` 幂等覆盖，不会误删其他文档）。
2. Web 搜索 MCP 是否默认开启？（旧项目开启了百炼 WebSearch；建议保留开关，默认开启、失败自动跳过）
3. 旧项目的图片摘要（VL 模型）和回答中的【图片】展示是否保留？（建议保留，旅游景点图片很有用）
