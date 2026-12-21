# 旅游领域智能客服系统 — 产品需求文档（PRD）

| 项目 | 内容 |
|---|---|
| 产品名称 | 旅游领域智能客服系统 |
| 文档版本 | v1.0 |
| 项目路径 | `E:\projects\travel_customer_service` |
| 技术参考 | `E:\konwledge_base_1015`（LangGraph / BGE-M3 / Milvus / MinerU 知识库问答项目） |
| 产品形态 | Web 应用（单后端服务 + 两个前端页面）+ OpenAPI 接口 |
| 当前状态 | 核心功能已实现并通过自动化测试（52 个用例） |

---

## 1. 背景与目标

### 1.1 背景
旅游业务中用户高频咨询交通、景点、线路、美食、酒店以及退改签、保险等政策问题。传统人工客服重复回答多、响应慢；同时用户也有闲聊陪伴与转接人工的需求。项目需要基于旅游知识库构建一个可独立启动的智能客服后端服务与两个网页。

### 1.2 产品目标
1. 提供**旅游知识问答**：基于用户上传的旅游资料进行检索增强问答，答案带引用来源，资料不足时拒答。
2. 提供**陪聊**：以旅游客服助手人设进行问候、感谢、告别、闲聊，不编造业务事实。
3. 提供**人工转接**：在用户主动要求、投诉、负面情绪、连续拒答等场景下创建工单并转交上下文给人工坐席。
4. 提供**知识文档导入**：支持 Word、PDF、Markdown 等格式，通过 MinerU 在线统一转 Markdown 后切分、向量化入库。
5. 满足交付要求：后端可独立启动、提交不含依赖、附测试截图。

### 1.3 范围说明（已确认）
- **保留**：知识咨询（RAG 问答）、陪聊、人工转接，以及必要的多轮会话上下文。
- **移除**：槽位收集/缺失追问、预订、查询订单、修改订单、退订退款等业务办理。
- 原始任务中的 `travel-data` 业务接口因范围简化当前不调用。

---

## 2. 用户与角色

| 角色 | 说明 | 使用入口 |
|---|---|---|
| 普通游客 / 咨询用户 | 上传知识文档（管理员/运营也可）、提问旅游知识、闲聊、发起转人工 | 页面一：文件导入解析页（`/`）；页面二：客服会话页（`/chat`） |
| 人工坐席客服 | 查看工单、接单、查看转接摘要与完整对话、回复用户、关闭工单并交还机器人 | Swagger `/docs` 中的 `/api/handoffs/*` 接口 |
| 系统管理员 / 运维 | 配置 `.env`、启动服务、检查依赖、初始化示例知识 | `scripts/check_env.py`、`scripts/seed_kb.py`、`/health` |

> 说明：按需求只做两个前端页面，人工坐席不单独设页面，通过接口演示。

---

## 3. 功能范围总览

| 模块 | 功能 | 优先级 |
|---|---|---|
| 文件导入解析页 | 上传文档（多文件/拖拽）、MinerU 在线转 Markdown、图片 VL 摘要与 MinIO 上传、切分、实体识别、向量化入库、节点进度展示、文档列表、检索测试 | P0 |
| 客服会话页 | 流式对话、引用来源卡片、图片展示、陪聊、转人工按钮、工单状态卡片、坐席回复显示、历史恢复/清空/新对话 | P0 |
| 知识问答 | 意图路由、旅游实体识别与对齐、多轮追问改写、三路召回（混合检索 / HyDE / Web MCP）、RRF 融合、重排、带引用生成、拒答 | P0 |
| 陪聊 | 旅游助手人设回复、无 LLM 模板兜底、负面情绪附转人工提示 | P1 |
| 多轮对话 | MongoDB 会话历史、指代消解改写、刷新/重启后历史恢复、清空会话 | P1 |
| 人工转接 | 转人工触发规则、工单创建、转接摘要、完整对话上下文、坐席接单/回复/关闭、连续拒答自动转人工 | P1 |
| 系统与运维 | 单服务启动、`/health` 组件体检、环境检查脚本、示例知识导入脚本、冒烟脚本 | P1 |

---

## 4. 功能需求详述

### 4.1 文件导入解析页（`/`，`web/page/upload.html`）

| 编号 | 需求 | 说明 |
|---|---|---|
| F-IMP-01 | 文件上传 | 支持点击选择与拖拽上传，支持多文件；格式：PDF、DOCX、DOC、PPTX、XLSX、Markdown、TXT、PNG/JPG/JPEG/WEBP；单文件默认 ≤ 50MB |
| F-IMP-02 | 文件校验 | 文件名不能为空/不能含路径、不能为空文件、大小限制、格式白名单；非法时任务标记失败并展示明确错误 |
| F-IMP-03 | 原始文件保存 | 本地保存到 `DATA_BASED_ROOT_DIR/YYYYMMDD/{task_id}/{原始文件名}`；原始文件尽力上传 MinIO `travel_files/时间戳/文件名` |
| F-IMP-04 | MinerU 在线转换 | 非 Markdown 文档调用 MinerU 在线 API：提交批次 → 上传文件 → 轮询结果 → 下载结果 zip → 提取 Markdown 与图片；MD 直通，TXT 包装为 `# 标题` 后直通 |
| F-IMP-05 | 图片理解 | 扫描 Markdown 图片引用，取前后 100 字上下文调用 VL 模型生成 ≤40 字中文摘要；上传 MinIO `images/{file_title}/{原文件名}`；将图片替换为 `![摘要](MinIO URL)`，使图片描述可被文本检索 |
| F-IMP-06 | 文档切分 | 按 Markdown 标题层级切分（忽略代码块内 #）；超长章节用递归分隔符切分并给子块加标题前缀；同标题下过短相邻块合并；默认最大 700、重叠 100、最短合并阈值 120（可配置） |
| F-IMP-07 | 元数据 | 每个切片带 `chunk_index / title / parent_title / heading_path / part / file_title / source / city / category / entity_name / chunk_id` |
| F-IMP-08 | 旅游实体识别 | 取前 3 个切片（≤2500 字）让 LLM 输出 `{entities:[{name,type,aliases}], category, city}`；LLM 不可用时回退为文件名实体；把实体名/分类/城市回填到切片；实体写入 `kb_entities`（含 dense+sparse 向量） |
| F-IMP-09 | 向量化与入库 | 本地 BGE-M3 一次前向生成 dense(1024)+sparse；批量大小默认 4；写入 Milvus `kb_chunks`（按 `file_title` 先删后插幂等覆盖）、`kb_entities` |
| F-IMP-10 | 任务进度 | 每个文件生成 `task_id`；页面展示节点进度：上传文件 → 入口校验 → 文档转 Markdown → 图片理解与上传 → 文档切分 → 旅游实体识别 → 向量化 → 写入 Milvus；失败展示出错节点与原因 |
| F-IMP-11 | 文档列表与检索测试 | 展示已上传任务状态、切片数、实体数、分类、城市；提供检索测试输入框（只检索不生成，展示命中切片与分数） |

### 4.2 客服会话页（`/chat`，`web/page/chat.html`）

| 编号 | 需求 | 说明 |
|---|---|---|
| F-CHAT-01 | 对话发送 | 多行输入框，Enter 发送 / Shift+Enter 换行；发送中禁用按钮；问题不能为空 |
| F-CHAT-02 | 流式输出 | POST `/api/chat`（stream=true）触发后台任务，EventSource 连接 `/api/stream/{session_id}` 接收 `delta` 事件逐字渲染 |
| F-CHAT-03 | 引用来源 | 答案中 `[n]` 标记高亮；消息下方展示可展开的引用卡片：编号、标题、章节、来源（知识库/网页）、网页链接、摘要片段、相似度分数 |
| F-CHAT-04 | 图片展示 | 回答附带参考图片 URL 时在消息中渲染图片，加载失败自动隐藏；模型编造的图片 URL 会被服务端过滤 |
| F-CHAT-05 | 拒答展示 | 拒答消息以醒目样式展示，内容包含换问法建议与"转人工"引导 |
| F-CHAT-06 | 转人工 | 顶部常驻"转人工"按钮；点击后调用 `/api/sessions/{session_id}/handoff`，消息区显示排队提示与工单卡片（工单号、状态、优先级） |
| F-CHAT-07 | 坐席回复展示 | 转人工后页面每 3 秒轮询会话历史，人工坐席回复以"人工"头像消息显示 |
| F-CHAT-08 | 会话管理 | 会话 ID 存 `localStorage`；刷新/重进自动加载历史（含引用、图片、工单编号）；支持"清空对话"（调用 DELETE 接口）与"新对话"（切换新 session_id） |
| F-CHAT-09 | 页面导航 | 与文件导入页互相跳转；显示服务连接状态；提供 Swagger 入口 |

### 4.3 知识问答（RAG）

**处理流程**：
```
用户问题
 → a_node 路由与实体确认：读历史 → 路由（kb_qa/chitchat/handoff/complaint/other）→ 实体抽取与向量对齐 → 追问改写 → 用户消息落库
 → 三路并行召回：
      b_node 常规混合检索（dense COSINE + sparse IP，WeightedRanker 0.8/0.2，Top5）
      c_node HyDE（LLM 假设答案，"问题 + 假设答案" 混合检索，Top5）
      d_node 百炼 WebSearch MCP（可选开关，返回 title/url/snippet）
 → e_node RRF 融合（仅常规+HyDE 两路，k=60，最多 5 条）
 → f_node 合并本地 RRF 结果 + Web 结果 → DashScope qwen3-rerank 重排 → 断崖截断（3~10 名，绝对差≥0.5 或相对差≥25%，至少保留 3 条）
 → g_node 带引用生成 / 引用校验 / 拒答 / 图片处理 / 历史落库 / SSE 事件
```

| 编号 | 需求 | 说明 |
|---|---|---|
| F-RAG-01 | 意图路由 | LLM JSON 分类为主，关键词规则兜底并纠偏：转人工/人工客服→handoff；投诉/赔偿/强烈负面→complaint；纯问候/感谢/告别→chitchat；与旅游无关→other；其余 kb_qa |
| F-RAG-02 | 实体抽取与对齐 | LLM 抽取实体名；向量检索 `kb_entities` 判断相似度：≥0.8 确认实体并按 `entity_name` 过滤检索；0.6~0.8 列出候选反问"您是想咨询以下哪项…"；无实体/低分不做过滤走全局检索 |
| F-RAG-03 | 多轮追问改写 | LLM 结合历史将"它/那边/那"等改写为独立问题；无 LLM 时短追问拼接最近对话上下文 |
| F-RAG-04 | 引用生成 | Prompt 要求只依据参考内容回答，句末标注 `[1][2]`；参考内容超 12000 字截断；返回结构化 citations |
| F-RAG-05 | 拒答规则 | 满足任一即拒答并返回固定话术（含转人工引导）：无检索候选；生成结果无合法引用编号或引用编号越界；答案出现"知识库暂无相关信息/资料不足"等自述；意图为 other（超范围） |
| F-RAG-06 | 图片输出 | 从参考内容提取 Markdown 图片链接；校验模型输出的【图片】区块，只保留参考内容中真实存在的 URL，幻觉链接整块移除 |
| F-RAG-07 | 检索降级 | HyDE / Web 搜索失败仅记录 metadata 并跳过，不影响常规检索；LLM 回答失败由接口返回错误事件 |

### 4.4 陪聊

| 编号 | 需求 | 说明 |
|---|---|---|
| F-CHATBOT-01 | 陪聊触发 | 路由为 chitchat（纯问候、感谢、告别、闲聊）时进入陪聊节点，不检索知识库 |
| F-CHATBOT-02 | 人设与边界 | 旅游客服助手人设，简短自然，引导回旅游咨询；不编造票价、时间、订单、政策等事实 |
| F-CHATBOT-03 | 模板兜底 | LLM 不可用/失败时按关键词返回问候/感谢/告别/默认模板 |
| F-CHATBOT-04 | 负面情绪提示 | 消息含生气/失望/太差等负面词时，回复末尾提示可以说"转人工" |

### 4.5 多轮对话

| 编号 | 需求 | 说明 |
|---|---|---|
| F-MT-01 | 上下文维护 | MongoDB `chat_message` 保存每轮用户/助手/坐席消息（role/content/ts/intent/entities/citations/image_urls/refused/ticket_id） |
| F-MT-02 | 指代消解 | 路由阶段结合最近 6~12 条历史改写问题 |
| F-MT-03 | 会话恢复 | 页面刷新/重进按 session_id 拉取历史还原消息、引用、工单；清空会话调用 DELETE |
| F-MT-04 | 不做项 | 不做槽位收集、必填槽位追问、缺失澄清、待办任务栈、确认单 |

### 4.6 人工转接

| 编号 | 需求 | 说明 |
|---|---|---|
| F-HO-01 | 触发条件 | ① 用户消息含转人工/人工客服/真人/找客服等；② 页面"转人工"按钮；③ 投诉/强烈不满关键词；④ 连续拒答 ≥2 次自动转人工；⑤ 路由为 complaint |
| F-HO-02 | 工单创建 | 写入 MongoDB `handoff_tickets`：ticket_id、session_id、reason、priority（投诉/负面=high，其余 normal）、status=queued、summary、context（含 query + 最近 50 条对话 transcript）、messages、assigned_agent、resolution、时间戳 |
| F-HO-03 | 转接摘要 | 调用 LLM 基于转接原因与对话记录生成 100~200 字摘要；失败时使用模板兜底摘要 |
| F-HO-04 | 用户反馈 | 流式回复"已为您转接人工客服，工单号 Txxx，当前正在排队，请稍候…"；推送 handoff 事件；会话页展示工单卡片 |
| F-HO-05 | 坐席接口 | `GET /api/handoffs` 工单列表；`POST /{id}/accept` 接单（queued→accepted，分配 agent_id）；`POST /{id}/messages` 回复（queued 自动接单、写入工单 messages 与会话历史 role=agent）；`POST /{id}/close` 关闭（记录处理结果、是否交还机器人，写入"人工客服已结束本次服务…"消息） |
| F-HO-06 | 兜底 | 无坐席在线时保持排队提示；用户可等待或稍后刷新查看坐席回复 |

---

## 5. 业务规则汇总

| 规则 | 内容 |
|---|---|
| 转人工触发 | 用户主动 / 投诉 / 负面情绪 / 连续拒答 ≥2 次 / 规则无法处理 |
| 连续拒答判定 | 会话最近连续 2 条 assistant 消息被标记 `refused=true`，下一次知识问答自动转人工 |
| 实体对齐阈值 | 高置信 ≥0.8 确认；中置信 [0.6, 0.8) 反问候选；低置信/<0.6 忽略并走全局检索 |
| 检索召回 | 常规混合检索与 HyDE 各 Top5；RRF 只融合这两路最多 5 条；Web 结果与 RRF 结果合并后统一重排 |
| 重排截断 | 第 3~10 名之间，相邻分差 ≥0.5 或相对差 ≥25% 时截断；至少保留前 3 条；最终取 Top5 进入生成 |
| 引用规则 | 答案至少包含一个合法 `[n]`，且所有编号必须在 citations 范围内 |
| 拒答条件 | 无候选 / 引用校验失败 / 模型自述暂无信息 / 意图为 other |
| 文档幂等 | 同一 `file_title` 重新导入时先删除旧切片和旧实体，再写入新数据；MinIO 图片目录按 `file_title` 清理重建 |
| 会话标识 | 前端本地生成 `sess-xxx` 存入 localStorage，后端也支持不传 session_id 自动生成 |

---

## 6. 页面与交互需求

### 6.1 文件导入解析页（`/`）
- 顶部导航：品牌"旅游智能客服"、当前页"文件导入解析"、跳转"客服会话"/"API 文档"、服务连接状态。
- 上传区：点击选择 / 拖拽多文件。
- 任务列表：文件名、状态徽标（排队中/处理中/已完成/失败）、节点步骤条（已完成绿色、进行中蓝色）、结果元信息（切片数/实体数/分类/城市）、失败原因。
- 检索测试区：输入问题点击检索，返回命中片段列表（标题/章节/实体/分类/分数/内容摘要）。

### 6.2 客服会话页（`/chat`）
- 顶部导航 + 服务状态 + "转人工 / 清空对话 / 新对话"按钮。
- 欢迎消息（旅游客服助手说明）。
- 对话区：用户气泡、客服气泡、人工客服气泡（绿色样式）、拒答样式（浅红）；`[n]` 高亮；引用来源折叠卡片；图片；工单卡片。
- 输入区：多行输入 + 发送按钮 + 操作提示。
- 交互约定：流式过程显示"正在思考…"；收到 `final` 事件后以完整答案覆盖流式文本；转人工后启动坐席回复轮询。

---

## 7. 非功能需求

| 类别 | 要求 |
|---|---|
| 部署与启动 | 单命令启动后端：`uvicorn main:app --host 0.0.0.0 --port 8000`；外部依赖通过 `.env` 配置 |
| 依赖与配置 | 所有客户端懒加载，依赖不可达时服务仍可启动；`/health` 返回各组件配置与连通性；`.env` 不入库、`.venv/`、`data/` 等被 `.gitignore` 忽略 |
| 可观测性 | 结构化日志；每节点耗时写入 `state.metadata["node_ms"]`；任务节点进度可查询；`/health` 组件体检 |
| 安全 | 上传文件名防路径穿越、格式/大小限制；回答 HTML 转义防 XSS；模型幻觉图片链接过滤；`.env` 密钥不提交 |
| 性能 | 检索三路并行（asyncio.gather）；BGE-M3 批大小 4 适配 4GB 显存；RRF 候选最多 5 条再重排 |
| 容错降级 | HyDE / Web 搜索失败自动跳过；陪聊 LLM 失败用模板兜底；LLM 摘要失败用模板摘要；图片处理未配置 VL/MinIO 时跳过且不阻塞文本入库；rerank 失败会报错（与上个项目一致） |
| 兼容性 | Python 3.11；Windows 开发环境（路径、编码 gb18030 兜底）；现代浏览器（EventSource、fetch、localStorage） |

---

## 8. 数据与存储设计

| 存储 | 集合 / 路径 | 内容 |
|---|---|---|
| Milvus | `travel_kb_chunks`（`CHUNKS_COLLECTION`） | 切片：chunk_id、content、title、heading_path、parent_title、part、chunk_index、file_title、source、entity_name、category、city、dense_vector(1024, COSINE)、sparse_vector(IP) |
| Milvus | `travel_kb_entities`（`ENTITY_NAME_COLLECTION`） | 实体：entity_name、entity_type、aliases、file_title、category、city、dense_vector、sparse_vector |
| MongoDB | `travel_kb.chat_message` | 会话历史：session_id、role(user/assistant/agent)、content/text、intent、rewritten_query、entities、citations、image_urls、refused、ticket_id、ts；(session_id, ts) 索引 |
| MongoDB | `travel_kb.handoff_tickets` | 工单：ticket_id、session_id、reason、priority、status、summary、context、messages、assigned_agent、resolution、resume_bot、时间戳 |
| MinIO | `knowledge-base` 桶 | 原文件 `travel_files/YYYYMMDDHHMMSS/文件名`；文档图片 `images/{file_title}/{文件名}`（公开只读） |
| 本地磁盘 | `DATA_BASED_ROOT_DIR`（默认 `./data`） | `YYYYMMDD/{task_id}/` 原文件、转换后 Markdown、图片映射（内存） |
| 内存 | `task_utils`、`import_service._states` | 任务进度（done/running/status/error/result）与导入状态摘要 |

---

## 9. 接口需求（概览）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/`、`/chat` | 两个前端页面 |
| GET | `/health` | 组件配置与连通性检查 |
| GET | `/docs` | Swagger 接口文档 |
| POST | `/api/upload` | 多文件上传（multipart），返回 task_ids |
| GET | `/api/status/{task_id}` | 导入任务节点进度与结果 |
| GET | `/api/documents`、`/api/documents/{task_id}`、DELETE | 文档任务列表、详情（含切片预览）、移除记录 |
| POST | `/api/kb/search` | 检索调试（只做混合检索不生成） |
| POST | `/api/chat` | 对话 `{query, session_id, stream}`；stream=true 时配合 SSE |
| GET | `/api/stream/{session_id}` | SSE 事件流：delta / citations / handoff / done / final / error / agent_message |
| GET / DELETE | `/api/history/{session_id}` | 读取 / 清空会话历史 |
| POST | `/api/sessions/{session_id}/handoff` | 页面按钮触发转人工 |
| GET | `/api/handoffs`、`/api/handoffs/{ticket_id}` | 工单列表 / 详情 |
| POST | `/api/handoffs/{ticket_id}/accept` | 坐席接单 |
| POST | `/api/handoffs/{ticket_id}/messages` | 坐席回复 |
| POST | `/api/handoffs/{ticket_id}/close` | 关闭工单（可交还机器人） |

---

## 10. 验收标准

| 编号 | 验收项 | 预期结果 |
|---|---|---|
| AC-01 | 服务启动 | `uvicorn main:app --host 0.0.0.0 --port 8000` 启动成功；`/`、`/chat` 返回 200；`/health` 返回各组件状态 |
| AC-02 | Markdown 导入 | 上传 `.md` 文件后任务状态 completed，节点列表完整，文档列表显示切片数/实体/分类/城市；检索测试可命中 |
| AC-03 | MinerU 在线转换 | 上传 `.docx`/`.pdf` 等非 md 文档，经 MinerU 在线转换后完成导入；转换失败任务标记 failed 并显示原因 |
| AC-04 | 图片处理 | 文档含图片且配置 VL/MinIO 时，图片上传 MinIO 且 Markdown 替换为 `![摘要](url)`；未配置时跳过但不影响文本入库 |
| AC-05 | 知识问答带引用 | 提问知识库中存在的问题（如"西湖景区需要提前预约吗？"）返回答案带 `[n]` 引用，citations 含标题/来源/片段/分数 |
| AC-06 | 多轮追问 | 先问"西湖景区需要提前预约吗？"再问"它需要预约吗？"，改写问题包含"西湖景区"，能正确回答 |
| AC-07 | 拒答 | 提问知识库无资料或超范围问题（如"今天股市行情怎么样"），返回 `refused=true` 与拒答话术（含转人工提示），citations 为空 |
| AC-08 | 陪聊 | 发送"你好"等纯寒暄，返回陪聊回复，意图为 chitchat，citations 为空 |
| AC-09 | 转人工 | 发送"我要转人工"或投诉内容，返回工单号与排队提示，生成 `handoff_tickets` 记录（投诉为 high 优先级，摘要和 transcript 完整） |
| AC-10 | 连续拒答转人工 | 同一会话连续 2 次拒答后，下一次提问自动转人工 |
| AC-11 | 坐席流程 | 通过 Swagger 或接口接单、回复、关闭工单；坐席回复在用户会话历史中以 agent 角色出现；关闭后写入结束提示 |
| AC-12 | 会话历史 | 刷新会话页可恢复历史消息、引用、工单卡片；清空对话后历史为空 |
| AC-13 | SSE | 流式对话收到 delta → citations → done → final 事件；final 中 answer 完整 |
| AC-14 | 自动化测试 | `pytest -q` 全部通过（当前 52 passed） |
| AC-15 | 交付物 | 提交不含 `.venv/`、`.env`、`data/` 等依赖/密钥/运行数据；`docs/screenshots/` 包含测试截图 |

---

## 11. 测试与截图计划

### 11.1 自动化测试（已实现，52 个用例）
- 导入节点：上传校验、入口路由与原文件保存、MD/TXT/MinerU 转 MD、图片摘要与 MinIO 替换、标题/代码块切分、长切短合、实体识别回填与向量化、Milvus 写入、端到端 MD/DOCX 导入。
- 检索节点：实体对齐高/中/低三档与澄清、无实体全局检索、连续拒答转人工、路由规则、追问改写、RRF 融合、断崖截断、重排合并本地+Web、引用构造与校验、拒答与事件流、幻觉图片清理、陪聊模板/流式、转人工工单与摘要。
- 接口集成：上传→状态→列表→检索、`/api/chat` 问答/拒答/陪聊/多轮/转人工/SSE、工单列表/接单/回复/关闭、历史读取与清空。

### 11.2 测试截图清单（放 `docs/screenshots/`）
1. 服务启动日志 + `/health` 返回
2. Swagger `/docs`
3. 文件导入页：上传文档 + 节点进度 + 文档列表
4. 文件导入页：检索测试命中结果
5. 客服会话页：知识问答 + 引用来源卡片
6. 客服会话页：拒答示例
7. 客服会话页：多轮追问
8. 客服会话页：陪聊
9. 客服会话页：转人工工单卡片 + 坐席回复
10. Swagger 工单接口调用（接单/回复/关闭）
11. `pytest -q` 全绿结果

---

## 12. 交付要求

- 提交内容：源码、`requirements.txt`、`README.md`、`docs/`（架构、目录说明、PRD、截图）。
- 不提交：`.venv/`、`.env`（含密钥）、`data/`、`temp-files/`、`__pycache__/`、`.pytest_cache/`、模型缓存、`*.db`。
- 启动步骤写入 README：安装依赖 → 配置 `.env` → 检查依赖 → 初始化示例知识 → 启动 `uvicorn`。
- 环境依赖：MinerU 在线 Token、DashScope API Key（LLM/VL/Rerank/Web MCP）、本地 BGE-M3 模型（FlagEmbedding + torch）、Milvus、MongoDB、MinIO。

---

## 13. 技术方案摘要

| 环节 | 方案 |
|---|---|
| 后端框架 | Python 3.11 + FastAPI + Uvicorn + Pydantic |
| 文档转换 | MinerU 在线 API（`/file-urls/batch` → PUT → 轮询 `/extract-results/batch` → 下载 zip → 提取 MD + 图片） |
| 图片理解 | DashScope VL `qwen3-vl-plus` 生成摘要 + MinIO 存储 + Markdown 链接替换 |
| 切分 | Markdown 标题层级初切 + `RecursiveCharacterTextSplitter` 长切 + 短块合并 |
| 向量化 | 本地 BGE-M3（`BGEM3EmbeddingFunction`），dense 1024 + sparse |
| 向量库 | Milvus：dense COSINE + sparse IP，WeightedRanker(0.8, 0.2, norm_score=True) |
| 召回 | 常规混合检索 + HyDE + 百炼 WebSearch MCP（三路并行） |
| 融合与重排 | RRF（常规 + HyDE，k=60，Top5）→ 合并 Web → DashScope `qwen3-rerank` → 断崖截断（3~10 名，0.5 / 25%） |
| 生成 | DashScope `qwen-flash` OpenAI 兼容接口，流式输出，系统 Prompt 约束仅依据资料、标注引用、资料不足拒答 |
| 会话存储 | MongoDB（`chat_message`、`handoff_tickets`） |
| 实时通信 | SSE（asyncio.Queue + `delta/citations/handoff/done/final` 事件） |
| 前端 | 原生 HTML/CSS/JS 两个单文件页面 |

---

## 14. 风险与待改进项

| 风险/问题 | 说明 | 应对建议 |
|---|---|---|
| 本地 BGE-M3 依赖重 | FlagEmbedding + torch 体积大、首次加载慢；当前环境需安装完成后重建 Milvus 数据（之前 DashScope 兜底向量与 BGE 不兼容） | 按 requirements 安装依赖；提供 GPU/CPU 说明；导入前确认 embedding provider |
| 文档列表未持久化 | `/api/documents` 来自内存任务记录，服务重启后列表为空但 Milvus 切片仍在 | 文档元数据落 MongoDB |
| 删除文档未联动清理 | `DELETE /api/documents/{task_id}` 仅清内存记录，未删除 Milvus 向量和 MinIO 文件 | 增加按 file_title 删除向量/图片与本地文件 |
| 转人工会话状态未闭环 | 转人工后机器人未静音、重复点击会生成多张工单、坐席回复依赖轮询 | 增加会话状态（waiting_human/human）和未关闭工单去重；前端监听 `agent_message` |
| 坐席接口无鉴权 | `/api/handoffs/*` 任何人可调用 | 生产环境增加坐席认证与权限控制 |
| 流式拒答已输出内容 | 引用校验失败后 `final` 覆盖答案，但已流出的 `delta` 仍留在客户端/日志 | 前端以 `final` 为准；接口文档明确事件语义 |
| 阈值依赖经验值 | 实体对齐 0.8/0.6、断崖阈值沿用上个项目；不同语料/embedding 需实测 | 建立评测集（30~50 条知识问答 + 拒答样本 + 业务脚本）持续校准 |
| Web 结果占比较高 | 旅游时效性问题中 Web 来源可能排在本地知识前 | 可调整 RRF/Rerank 权重或提示优先本地资料 |

---

## 15. 里程碑

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0 | 项目骨架、配置、依赖连通性检查 | 已完成 |
| M1 | 导入管线：上传 → MinerU → 图片 → 切分 → 实体 → BGE-M3 → Milvus | 已完成（本地 BGE 依赖待安装后重建数据） |
| M2 | 检索管线：路由/实体对齐 → 三路召回 → RRF → 重排 → 带引用生成/拒答 | 已完成 |
| M3 | 陪聊、多轮历史、转人工工单与坐席接口、两个前端页面 | 已完成 |
| M4 | 自动化测试、脚本、README、截图与依赖清理提交 | 测试/脚本已完成；截图待补齐并提交 |
