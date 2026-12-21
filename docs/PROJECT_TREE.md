# 旅游领域智能客服系统 — 项目要求与节点目录大纲

> 项目路径：`E:\projects\travel_customer_service`
> 当前状态：目录与空占位文件已按 v4（沿用上个项目 `E:\konwledge_base_1015` 技术路线）生成，尚未编写代码。
> 架构详情见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 一、本项目之前确认的要求

### 1. 原始交付要求
- 实现旅游领域的智能客服系统；业务接口原要求使用 `travel-data`。
- 交付时**能启动后端服务**（单命令启动）。
- 完成方式不限。
- 最终提交**不含依赖**的代码 + **测试截图**（`.gitignore` 排除 `.venv/`、`.env`、运行时数据等；截图放 `docs/screenshots/`）。

### 2. 范围简化后的功能要求
- 只保留三大能力：**知识咨询（RAG 问答）+ 陪聊 + 转人工**。
- **不做**填槽追问；**不做**预订、查询订单、修改订单、退订退款等业务办理（因此 `travel-data` 当前不调用，后续若恢复业务办理再接回）。
- 原「意图与槽位」简化为**轻量路由**：`kb_qa / chitchat / human / complaint / other`，不抽取槽位。
- 保留精简的多轮对话：会话上下文维护、追问改写（指代消解）、会话历史可恢复；不做槽位追问/缺失澄清。

### 3. 知识问答要求
- 覆盖交通、景点、线路、美食、酒店、通用政策（退改签/保险/发票等）旅游资料。
- 检索增强问答，回答**带引用来源**；资料不足 / 不相关 / 超范围时**拒答**并给出引导与转人工选项。
- 回答支持展示图片（【图片】区块，来自切片中的 MinIO 图片或联网结果）。

### 4. 导入模块要求
- 导入用户提供的文档，格式包括 **Word、PDF、Markdown 等**（支持 pdf / docx / doc / pptx / xlsx / txt / md / 图片）。
- 通过 **MinerU 在线方式**统一转换为 Markdown。
- 对 Markdown 处理图片（VL 模型生成摘要 + 上传 MinIO + 替换图片链接）、数据切分、向量化并写入 Milvus。

### 5. 检索模块要求
- 理解客户问题（路由、实体识别/对齐、多轮追问改写）。
- 在数据库中进行向量化对比（BGE-M3 稠密+稀疏向量 + Milvus 混合检索 + HyDE + RRF + 重排 + 可选 Web 搜索）。
- 生成答案并保存会话历史。

### 6. 人工转接要求
- 触发条件：用户主动要求、投诉、情绪升级、连续拒答/规则无法处理、依赖服务异常。
- 转人工时创建工单，生成转接摘要（用户关注话题、引用来源、情绪、拒答次数、建议下一步）并附完整对话上下文（transcript）。
- 坐席通过接口接单、查看摘要与对话、回复、关闭工单、交还机器人。

### 7. 页面要求（只做两个页面）
- **页面一**：用户上传文件、解析文件（文件导入解析页 `/`，`web/page/upload.html`）。
- **页面二**：客服的会话页面（`/chat`，`web/page/chat.html`）。
- 不单独做坐席页面；人工坐席通过 `/api/handoffs/*` 接口（Swagger `/docs`）演示，用户侧在会话页看到转人工状态和坐席回复。

### 8. 技术路线要求（沿用上个项目）
- LangGraph 状态图 + 节点类；FastAPI 单服务；SSE 流式输出；任务节点级进度。
- BGE-M3 本地稠密（1024 维）+ 稀疏向量；Milvus 混合检索（dense COSINE + sparse IP，权重 0.8/0.2）。
- DashScope LLM（`qwen-flash` 等）、VL（`qwen3-vl-plus`）、重排（`qwen3-rerank`）。
- MongoDB 存对话历史与工单；MinIO 存原文件与图片；百炼 WebSearch MCP 保留（可开关，失败自动跳过）。
- 复用上个项目 `.env`：真实 DashScope Key、`192.168.10.150` 的 Milvus / MongoDB / MinIO、正确的 BGE-M3 本地路径、rerank 与 MCP 配置（实现阶段同步并补充新配置项）。

---

## 二、节点目录大纲（已生成到项目）

```
travel_customer_service/
├─ main.py                                    # 单服务入口：uvicorn main:app，挂载两页面与全部路由
├─ config/                                    # 配置层（config/*.py 从 .env 读取）
│  ├─ __init__.py
│  ├─ lm_config.py                            #   LLM / VL 模型：OPENAI_API_BASE、OPENAI_API_KEY、LLM_DEFAULT_MODEL、VL_MODEL、temperature
│  ├─ embedding_config.py                     #   BGE-M3：BGE_M3_PATH、BGE_DEVICE、BGE_FP16
│  ├─ milvus_config.py                        #   MILVUS_URL、CHUNKS_COLLECTION=kb_chunks、ENTITY_NAME_COLLECTION=kb_entities
│  ├─ minio_config.py                         #   MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY/BUCKET_NAME/IMG_DIR
│  ├─ mineru_config.py                        #   MINERU_BASE_URL、MINERU_API_TOKEN
│  ├─ reranker_config.py                      #   TEXT_RERANK_MODEL=qwen3-rerank、TEXT_RERANK_INSTRUCT
│  ├─ mcp_config.py                           #   MCP_DASHSCOPE_BASE_URL（百炼 WebSearch）
│  └─ app_config.py                           #   路径与开关：DATA_BASED_ROOT_DIR、WEB_SEARCH_ENABLED、RERANK_MIN_SCORE、RETRIEVE_TOP_K 等
├─ processor/
│  ├─ __init__.py
│  ├─ import_processor/                       # 【导入管线】LangGraph
│  │  ├─ __init__.py
│  │  ├─ base.py                              #   节点基类 BaseNode（日志、异常包装）
│  │  ├─ state.py                             #   ImportGraphState + 默认状态
│  │  ├─ exceptions.py                        #   导入异常类型
│  │  ├─ import_config.py                     #   切分/模型/存储参数（最大 2000、最小 500、批次等）
│  │  ├─ main_graph.py                        #   KBImportWorkflow：a → b → c → d → e → f → g
│  │  └─ node/
│  │     ├─ __init__.py
│  │     ├─ a_node_entry.py                   # 节点1 入口校验与路由：md 直通、txt 包装、docx/doc/pdf/pptx/xlsx/图片走 MinerU
│  │     ├─ b_node_doc_to_md.py               # 节点2 MinerU 在线转 MD：file-urls/batch → PUT 上传 → 轮询结果 → 下载 zip → 取 full.md
│  │     ├─ c_node_md_img.py                  # 节点3 MD 图片：扫描引用 → VL 模型生成摘要 → 上传 MinIO → 替换图片链接
│  │     ├─ d_node_document_split.py          # 节点4 文档切分：标题初切 → 长块递归切分 → 短块合并（带 title/parent_title/part）
│  │     ├─ e_node_entity_recognition.py      # 节点5 旅游实体识别：LLM 识别实体/分类/城市 → 写 kb_entities + 回填切片
│  │     ├─ f_node_bge_embedding.py           # 节点6 BGE-M3 向量化：批量生成 dense(1024) + sparse
│  │     └─ g_node_import_milvus.py           # 节点7 入库 Milvus：按 file_title 幂等删除旧数据 → 批量插入 kb_chunks → 回写 chunk_id
│  └─ query_processor/                        # 【检索管线】LangGraph
│     ├─ __init__.py
│     ├─ base.py                              #   节点基类
│     ├─ state.py                             #   QueryGraphState（query/session/history/intent/entities/chunks/rrf/reranked/answer/citations...）
│     ├─ main_graph.py                        #   KBQueryWorkflow：a 路由分发 → 并行 b/c/d → e RRF → f 重排 → g 答案
│     ├─ prompt/
│     │  ├─ __init__.py
│     │  ├─ query_route.py                    #   路由 + 实体抽取 + 追问改写 Prompt
│     │  ├─ entity_recognition.py             #   导入时识别旅游实体 Prompt
│     │  ├─ hyde.py                           #   HyDE 假设答案 Prompt
│     │  ├─ answer.py                         #   回答 Prompt（参考内容编号引用 + 历史 + 图片 + 拒答）
│     │  ├─ chitchat.py                       #   陪聊人设 Prompt
│     │  └─ handoff_summary.py                #   转接摘要 Prompt
│     └─ node/
│        ├─ __init__.py
│        ├─ a_node_route_and_entity.py        # 节点1 读 Mongo 历史 → 轻量路由 → 实体抽取与对齐 → 追问改写
│        ├─ b_node_search_embedding.py        # 节点2 常规混合检索（有实体按实体过滤，无实体全局检索）
│        ├─ c_node_search_hyde.py             # 节点3 HyDE 检索（LLM 假设答案 + 问题向量化 → 混合检索）
│        ├─ d_node_web_search_mcp.py          # 节点4 百炼 WebSearch MCP（开关控制，失败跳过）
│        ├─ e_node_rrf.py                     # 节点5 RRF 融合多路召回
│        ├─ f_node_rerank.py                  # 节点6 DashScope 重排 + 断崖截断 + 最低分阈值
│        ├─ g_node_answer.py                  # 节点7 答案生成（流式 SSE）、引用校验、拒答、图片提取、存历史
│        ├─ h_node_handoff.py                 # 节点8 转人工：触发判定 → 建工单 + 转接摘要 + 提示
│        └─ i_node_chitchat.py                # 节点9 陪聊：人设回复（无 LLM 时模板兜底）
├─ utils/                                     # 工具层
│  ├─ __init__.py
│  ├─ embedding_utils.py                      #   BGEM3EmbeddingFunction 单例 + generate_embeddings(dense/sparse)
│  ├─ llm_utils.py                            #   ChatOpenAI 客户端缓存（支持 json_mode）
│  ├─ milvus_utils.py                         #   MilvusClient 单例、混合检索请求、WeightedRanker、字符串转义
│  ├─ reranker_http_utils.py                  #   DashScope TextReRank 打分
│  ├─ minio_utils.py                          #   MinIO 客户端与桶策略
│  ├─ mineru_utils.py                         #   MinerU 在线上传/轮询/下载/解压
│  ├─ mongo_history_utils.py                  #   会话历史读写（role/intent/citations/image_urls）
│  ├─ mongo_handoff_utils.py                  #   工单读写（创建/查询/接单/回复/关闭）
│  ├─ sse_utils.py                            #   SSE 事件与每会话队列
│  ├─ task_utils.py                           #   任务与节点级进度（running/done/status）
│  ├─ json_format_utils.py                    #   Mongo ObjectId 等 JSON 编码
│  └─ logger.py                               #   日志
├─ web/
│  ├─ __init__.py
│  ├─ api/
│  │  ├─ __init__.py
│  │  ├─ import_service.py                    # 导入 API：/api/upload、/api/status/{task_id}、/api/documents、/api/kb/search
│  │  └─ query_service.py                     # 会话 API：/api/chat、/api/stream/{session_id}、/api/history/{id}、/api/handoffs/*
│  └─ page/
│     ├─ upload.html                          # 页面一：文件导入解析页（上传、节点进度、文档列表、检索测试）
│     └─ chat.html                            # 页面二：客服会话页（流式、引用来源、图片、转人工）
├─ tests/
│  ├─ __init__.py
│  ├─ conftest.py                             # 夹具：FakeLLM / FakeEmbedding / FakeMilvus / FakeMinerU / 测试客户端
│  ├─ unit/
│  │  ├─ __init__.py
│  │  ├─ test_import_nodes.py                 # 入口路由、MinerU 结果解析、切分（标题/长切/短合）、入库幂等
│  │  ├─ test_entity_align.py                 # 实体抽取与对齐（高/中/低分分支）
│  │  ├─ test_retrieval_nodes.py              # 检索、RRF、断崖截断、最低分阈值
│  │  ├─ test_router.py                       # 轻量路由与关键词兜底
│  │  ├─ test_handoff.py                      # 转人工触发规则、工单摘要
│  │  └─ test_guardrails.py                   # 引用校验、拒答判定
│  └─ integration/
│     ├─ __init__.py
│     ├─ test_upload_api.py                   # 上传 → 任务进度 → 文档列表
│     ├─ test_chat_api.py                     # 问答带引用 / 无实体全局检索 / 拒答 / 多轮追问 / 陪聊 / 历史
│     └─ test_handoff_api.py                  # 转人工 → 工单 → 接单 → 回复 → 关闭
├─ scripts/
│  ├─ check_env.py                            # 检查 .env 与 Milvus/Mongo/MinIO/MinerU/BGE 连通性
│  ├─ seed_kb.py                              # 导入 seeds/ 示例文档
│  └─ smoke_test.py                           # 启动后冒烟测试核心接口
├─ seeds/                                     # 示例旅游知识文档（交通/景点/线路/美食/酒店/政策）
├─ data/                                      # DATA_BASED_ROOT_DIR 运行目录（gitignore）
├─ docs/
│  ├─ ARCHITECTURE.md                         # 架构大纲 v4
│  ├─ PROJECT_TREE.md                         # 本文件
│  └─ screenshots/                            # 测试截图
├─ .env                                       # 本地配置（不提交）
├─ .env.example                               # 配置模板
├─ .gitignore
├─ requirements.txt                           # 依赖清单（已锁定版本）
├─ pytest.ini                                 # pytest 配置（asyncio_mode=auto）
└─ README.md
```

---

## 三、节点执行顺序与需求对应关系

### 导入管线（用户上传 → MinerU → MD → 切分 → 向量化入库）
`a_node_entry` → 条件路由 → `b_node_doc_to_md`（MinerU 在线）→ `c_node_md_img` → `d_node_document_split` → `e_node_entity_recognition` → `f_node_bge_embedding` → `g_node_import_milvus`

| 需求 | 对应节点/模块 |
|---|---|
| Word/PDF/MD 等上传、MinerU 在线统一转 MD | `a_node_entry`、`b_node_doc_to_md`、`utils/mineru_utils.py` |
| 图片摘要与展示 | `c_node_md_img`、MinIO、`g_node_answer` 图片提取 |
| 数据切分 | `d_node_document_split`、`utils`/`import_config.py` |
| 向量化入库 | `e_node_entity_recognition`、`f_node_bge_embedding`、`g_node_import_milvus` |
| 导入页面与节点进度 | `web/page/upload.html`、`web/api/import_service.py`、`utils/task_utils.py` |

### 检索管线（理解问题 → 向量对比 → 生成答案）
`a_node_route_and_entity` → 条件分支：
- `kb_qa / other` → 并行 `b_node_search_embedding`、`c_node_search_hyde`、`d_node_web_search_mcp` → `e_node_rrf` → `f_node_rerank` → `g_node_answer`
- `chitchat` → `i_node_chitchat` → `g_node_answer`（收尾保存）
- `human / complaint` → `h_node_handoff` → `g_node_answer`（收尾保存）
- 实体有歧义 → 直接生成反问选项 → `g_node_answer`

| 需求 | 对应节点/模块 |
|---|---|
| 意图路由（咨询/陪聊/转人工/投诉/其他） | `a_node_route_and_entity`、`prompt/query_route.py` |
| 多轮上下文、追问改写、会话恢复 | `utils/mongo_history_utils.py`、`a_node_route_and_entity`、`/api/history/{session_id}` |
| 向量化对比与混合检索 | `b_node_search_embedding`、`c_node_search_hyde`、`utils/embedding_utils.py`、`utils/milvus_utils.py` |
| 联网补充 | `d_node_web_search_mcp`（`WEB_SEARCH_ENABLED` 开关） |
| 融合与重排 | `e_node_rrf`、`f_node_rerank`、`utils/reranker_http_utils.py` |
| 带引用答案 / 拒答 / 图片 | `g_node_answer`、`prompt/answer.py`、`docs/screenshots/` |
| 陪聊 | `i_node_chitchat`、`prompt/chitchat.py` |
| 转人工（工单 + 摘要 + 上下文） | `h_node_handoff`、`prompt/handoff_summary.py`、`utils/mongo_handoff_utils.py`、`web/api/query_service.py` |
| 会话页面 | `web/page/chat.html` |
