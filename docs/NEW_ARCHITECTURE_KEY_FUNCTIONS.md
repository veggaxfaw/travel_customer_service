# 新架构关键函数目录（评审稿）

> 按当前新版目录与节点职责整理。函数名是建议接口，尚未假定具体实现方式；外部网络、数据库、对象存储和模型调用建议使用 `async`，纯文本处理保持同步。节点间统一通过 State 传递数据，错误使用项目自定义异常。

## 1. 单服务入口与配置

| 模块 | 建议关键函数 | 职责 |
|---|---|---|
| `main.py` | `create_app()` | 创建 FastAPI 应用，注册导入/查询路由、异常处理和生命周期 |
| | `lifespan(app)` | 初始化配置、Mongo/Milvus/MinIO 等客户端及后台任务，退出时关闭连接 |
| | `mount_pages(app)` | 挂载上传页和客服会话页 |
| `config/app_config.py` | `load_app_config()` | 读取并校验应用级配置，如环境、超时、上传限制和功能开关 |
| `config/lm.py` | `load_lm_config()` | 加载聊天模型、VL 模型的服务地址、模型名、密钥和生成参数 |
| `config/embedding.py` | `load_embedding_config()` | 加载 BGE-M3 地址、模型名、批量大小及 dense/sparse 维度参数 |
| `config/milvus.py` | `load_milvus_config()` | 加载连接信息、数据库名、集合名和索引配置 |
| `config/minio.py` | `load_minio_config()` | 加载桶名、访问凭据和对象路径配置 |
| `config/mineru.py` | `load_mineru_config()` | 加载 MinerU API 地址、Token、轮询间隔和超时 |
| `config/reranker.py` | `load_reranker_config()` | 加载 qwen3-rerank 参数、截断阈值及候选数量 |
| `config/mcp.py` | `load_mcp_config()` | 加载 WebSearch MCP 开关、服务地址和调用超时 |

## 2. 导入管线 `processor/import_processor/`

### 2.1 基础类型与编排

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `base.py` | `ImportNode.run(state)` | 定义导入节点统一协议、依赖注入和通用日志/耗时记录 |
| | `validate_node_output(state)` | 检查节点输出满足 State 约定 |
| `state.py` | `ImportState.from_upload(...)` | 创建导入状态，记录文件、任务 ID 和初始状态 |
| | `ImportState.update_status(status, **data)` | 更新阶段和节点产物 |
| | `ImportState.to_result()` | 转成 API 可返回的安全结果，不暴露密钥或内部异常细节 |
| `exceptions.py` | `ImportErrorBase(...)` | 导入异常基类，携带节点名、错误码和可读信息 |
| | `raise_import_error(node, cause)` | 包装底层异常并保留原始异常链 |
| `import_config.py` | `load_import_config()` | 读取上传大小、切分参数、图片处理和重试配置 |
| `main_graph.py` | `build_import_graph(dependencies)` | 创建节点并按 a→g 顺序连接 |
| | `run_import(state)` | 执行整条导入管线，统一状态持久化、失败处理和任务结果 |

### 2.2 导入节点

| 节点 | 建议关键函数 | 职责与关键输出 |
|---|---|---|
| `node/a_node_entry.py` | `validate_upload(file_name, content, config)` | 校验扩展名、大小、空文件和文件名安全性；支持 md/docx/doc/pdf/pptx/xlsx/图片 |
| | `detect_file_type(file_name, content)` | 根据扩展名/文件头识别格式，避免只信任客户端 MIME |
| | `entry_node(state)` | 写入任务基础信息；md 标记为直通，其他支持格式转到 MinerU 节点 |
| `node/b_node_doc_to_md.py` | `submit_mineru_task(file_ref)` | 向 MinerU 提交转换任务并获取任务标识 |
| | `poll_mineru_task(task_id, timeout)` | 轮询任务直到成功、失败或超时 |
| | `download_mineru_markdown(task_result)` | 下载并解析转换结果，定位 Markdown 和资源文件 |
| | `doc_to_md_node(state)` | md 直通；其余文档转 Markdown 并记录产物路径 |
| `node/c_node_md_img.py` | `extract_markdown_images(markdown)` | 找出 Markdown 图片链接及本地/压缩包资源 |
| | `summarize_image(image_bytes, vl_client)` | 调用 VL 模型生成图片内容摘要，失败时返回可记录的降级结果 |
| | `upload_image_to_minio(image, object_key)` | 上传图片并返回稳定对象地址 |
| | `replace_image_links(markdown, replacements)` | 将图片引用替换为 MinIO 地址并追加可检索的图片摘要文本 |
| | `md_image_node(state)` | 处理文档内图片，更新 Markdown 和图片对象清单 |
| `node/d_node_document_split.py` | `split_by_headings(markdown)` | 按标题构造结构化章节 |
| | `split_long_section(section, max_length, overlap)` | 对超长章节切分，尽量保留段落/句子边界和重叠上下文 |
| | `merge_short_chunks(chunks, min_length, max_length)` | 合并过短相邻块，同时避免超过长度上限或跨越不相关章节 |
| | `build_chunk_metadata(chunk, document)` | 写入 file_title、标题路径、序号、来源、城市/分类等元数据 |
| | `document_split_node(state)` | 产出最终 chunks 列表 |
| `node/e_node_entity_recognition.py` | `extract_travel_entities(text, llm)` | 识别城市、景点、交通、酒店、餐饮、线路、时间等旅游实体 |
| | `normalize_entity_name(entity)` | 规范实体名、类型和别名 |
| | `build_entity_records(chunks, entities)` | 构造 kb_entities 记录及 chunk/entity 关联 |
| | `entity_recognition_node(state)` | 识别实体并将实体记录附加到导入状态 |
| `node/f_node_bge_embedding.py` | `embed_dense(texts, client)` | 批量获取 BGE-M3 dense 向量 |
| | `embed_sparse(texts, client)` | 获取 sparse 向量/权重表示 |
| | `embed_chunks_dense_sparse(chunks)` | 对块批量向量化，校验数量和维度并关联原块 ID |
| | `bge_embedding_node(state)` | 将 dense+sparse 结果写回状态供 Milvus 节点使用 |
| `node/g_node_import_milvus.py` | `build_chunk_entities(chunks, vectors)` | 映射为 kb_chunks schema 字段 |
| | `upsert_by_file_title(file_title, rows)` | 以 file_title 为幂等键更新或替换既有块，避免重复导入 |
| | `upsert_kb_entities(records)` | 幂等写入旅游实体记录 |
| | `import_milvus_node(state)` | 写入块与实体，返回导入数量和完成状态 |

## 3. 查询管线 `processor/query_processor/`

### 3.1 基础类型与编排

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `base.py` | `QueryNode.run(state)` | 定义查询节点协议及通用依赖、日志和耗时字段 |
| | `emit_event(event_type, payload)` | 将节点结果转换为统一 SSE 事件（如适用） |
| `state.py` | `QueryState.from_request(request)` | 建立查询状态，包含 query、session_id、用户信息和历史 |
| | `QueryState.add_candidates(source, rows)` | 记录不同检索通道的候选及来源标识 |
| | `QueryState.to_response()` | 生成 API 响应或流式完成事件所需数据 |
| `main_graph.py` | `build_query_graph(dependencies)` | 构造路由、检索、融合、重排、回答/转接/陪聊分支 |
| | `run_query(state)` | 执行图并处理分支、节点错误及最终状态 |

### 3.2 查询提示词 `prompt/`

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `query_route.py` | `build_query_route_prompt(query, history)` | 生成意图路由提示词，要求模型按固定 JSON schema 输出 |
| `entity_recognition.py` | `build_query_entity_prompt(query)` | 生成查询实体抽取提示词 |
| `hyde.py` | `build_hyde_prompt(query, entities)` | 生成 HyDE 假设性答案提示词，供向量召回使用 |
| `answer.py` | `build_answer_prompt(query, contexts, images)` | 约束回答依据检索证据并输出引用；支持图片上下文 |
| `chitchat.py` | `build_chitchat_prompt(history, query)` | 生成简洁、友好的陪聊提示 |
| `handoff_summary.py` | `build_handoff_summary_prompt(history, reason)` | 生成供人工坐席阅读的需求摘要、已确认信息和待处理事项 |

### 3.3 查询节点

| 节点 | 建议关键函数 | 职责与关键输出 |
|---|---|---|
| `node/a_node_route_and_entity.py` | `load_query_history(session_id)` | 读取 Mongo 会话历史和已有摘要 |
| | `route_query(query, history)` | 输出 kb_qa/chitchat/handoff/complaint 等意图及置信度 |
| | `recognize_query_entities(query)` | 抽取城市、景点、日期、交通等查询实体 |
| | `align_entities(entities, kb_entities)` | 对齐知识库规范名和别名，生成过滤条件 |
| | `rewrite_followup(query, history, entities)` | 将依赖上下文的追问改写为独立查询 |
| | `route_and_entity_node(state)` | 加载历史、路由、实体识别对齐及追问改写 |
| `node/b_node_search_embedding.py` | `build_hybrid_query(query, entities)` | 组装 dense/sparse 检索输入和元数据过滤条件 |
| | `search_dense_sparse(query, filters, top_k)` | 执行 Milvus dense+sparse 混合召回 |
| | `search_embedding_node(state)` | 写入常规检索候选及分数 |
| `node/c_node_search_hyde.py` | `generate_hypothetical_answer(query, entities)` | 生成 HyDE 文本；记录失败但不影响其他召回通道 |
| | `search_hyde(hypothesis, filters, top_k)` | 用假设文本进行向量召回 |
| | `search_hyde_node(state)` | 产出 HyDE 候选，允许配置关闭或失败跳过 |
| `node/d_node_web_search_mcp.py` | `build_web_search_query(query, entities)` | 生成适合 WebSearch 的简洁搜索词 |
| | `call_bailian_websearch(query, timeout)` | 调用百炼 WebSearch MCP 并规范化结果 |
| | `web_search_mcp_node(state)` | 检查开关并调用 MCP；关闭、超时或错误时返回空候选继续流程 |
| `node/e_node_rrf.py` | `reciprocal_rank_fusion(result_sets, k)` | 按倒数排名融合常规、HyDE 和 Web 结果，并合并重复文档 |
| | `rrf_node(state)` | 生成融合候选及各召回来源排名信息 |
| `node/f_node_rerank.py` | `rerank_candidates(query, candidates)` | 调用 qwen3-rerank 并规范化相关性分数 |
| | `truncate_score_cliff(results, min_score, cliff_delta)` | 根据绝对阈值/分数断崖去掉明显不相关尾部候选 |
| | `rerank_node(state)` | 重排、截断并保存最终上下文候选 |
| `node/g_node_answer.py` | `build_answer_context(candidates)` | 编号组织文本、图片、来源元数据，建立引用映射 |
| | `stream_grounded_answer(query, context, history)` | 流式生成仅基于证据的回答片段 |
| | `validate_answer_citations(answer, citations)` | 检查引用编号和引用来源有效性 |
| | `should_refuse(candidates, answer, threshold)` | 根据证据分数、内容和引用判断拒答 |
| | `persist_query_turn(session_id, user_message, answer, citations)` | 保存用户消息、助手回答、引用和意图到历史库 |
| | `answer_node(state)` | 串联生成、引用/拒答校验、图片输出、历史保存和 SSE 事件 |
| `node/h_node_handoff.py` | `build_handoff_context(history, query)` | 组合最近对话、摘要、用户问题及已识别实体 |
| | `create_handoff_ticket(session_id, reason, summary, context)` | 创建人工工单并写入 Mongo |
| | `handoff_node(state)` | 生成摘要、建工单、更新会话状态并返回转接事件 |
| `node/i_node_chitchat.py` | `stream_chitchat(query, history)` | 流式生成陪聊回复，不进入知识检索 |
| | `persist_chitchat_turn(session_id, query, answer)` | 保存陪聊轮次 |
| | `chitchat_node(state)` | 生成/保存陪聊内容并返回对应事件 |

## 4. 公共工具 `utils/`

| 模块 | 建议关键函数 | 职责 |
|---|---|---|
| `utils/embedding.py` | `embed_dense(texts)` / `embed_sparse(texts)` | 统一封装 BGE-M3 请求、批处理、重试和响应校验 |
| `utils/llm.py` | `chat(messages, **options)` / `chat_stream(messages, **options)` | 统一封装聊天/VL 模型请求、超时、重试和流式结果 |
| `utils/milvus.py` | `ensure_collection(name, schema)` / `upsert(collection, rows)` / `hybrid_search(...)` | 管理集合、幂等写入和 dense+sparse 检索 |
| `utils/reranker.py` | `rerank(query, documents)` | 调用 reranker 并返回带原始 ID 的排序结果 |
| `utils/minio.py` | `upload_object(bucket, key, data, content_type)` / `get_object(...)` | 上传、读取和生成对象访问地址 |
| `utils/mineru.py` | `convert_file(path)` | 封装 MinerU 提交、轮询、下载和结果解包 |
| `utils/mongo_history.py` | `get_history(session_id, limit)` / `append_message(...)` / `save_summary(...)` | 会话历史读取、消息追加和摘要保存 |
| `utils/mongo_handoff.py` | `create_ticket(...)` / `update_ticket(...)` / `get_ticket(...)` | 工单创建、状态更新和查询 |
| `utils/sse.py` | `format_sse(event, data)` / `stream_events(async_iterable)` | 统一 SSE 格式及结束事件处理 |
| `utils/task.py` | `create_task(coro)` / `track_task(task_id, task)` | 管理后台导入任务与状态查询 |
| `utils/logger.py` | `get_logger(name)` / `log_node_result(...)` | 结构化日志和节点耗时记录，敏感字段脱敏 |
| `utils/json.py` | `parse_json_object(text)` / `safe_json_dump(value)` | 处理模型 JSON 输出、围栏和序列化异常 |

## 5. API 服务层与页面

| 模块 | 建议关键函数 | 职责 |
|---|---|---|
| `web/api/import_service.py` | `submit_import(upload)` | 接收上传、创建 ImportState 并启动导入任务 |
| | `get_import_status(task_id)` | 返回节点状态、错误信息和导入数量 |
| `web/api/query_service.py` | `query(request)` | 调用查询图并返回普通响应 |
| | `query_stream(request)` | 将图节点事件转换为 SSE 响应 |
| `web/page/upload.html` | `uploadFile()` / `pollImportStatus(taskId)` | 上传文件、显示导入阶段和失败原因 |
| `web/page/chat.html` | `sendQuery()` / `consumeSse()` / `restoreSession()` | 发送消息、显示流式答案/引用/图片/转人工状态并恢复会话 |

## 6. 脚本与测试建议

| 节点 | 建议入口/测试函数 | 验证内容 |
|---|---|---|
| `scripts/check_env.py` | `main()` | 检查必需环境变量、服务连通性和配置缺项，不打印密钥 |
| `scripts/seed_kb.py` | `main()` | 从 seeds 导入并验证幂等更新 |
| `scripts/smoke_test.py` | `main()` | 检查健康、文档导入、查询和 SSE 主路径 |
| `tests/conftest.py` | `fake_llm`、`fake_mineru`、`fake_milvus`、`fake_minio`、临时 Mongo fixtures | 隔离外部服务，提供确定性数据 |
| `tests/unit/` | 导入节点、路由/实体、混合检索/RRF、重排/拒答、SSE 等单测 | 覆盖每个节点的正常、空结果、超时和异常分支 |
| `tests/integration/` | 导入 API、查询 API、转人工 API 流程测试 | 覆盖上传至入库、带引用回答、MCP 失败跳过和工单闭环 |

## 7. 建议的 State 字段

### `ImportState`

`task_id`、`file_title`、`file_name`、`file_type`、`file_hash`、`source_path`、`markdown`、`markdown_path`、`image_assets`、`chunks`、`entities`、`status`、`current_node`、`error`、`created_at`、`updated_at`。

### `QueryState`

`request_id`、`session_id`、`query`、`history`、`intent`、`entities`、`filters`、`rewritten_query`、`dense_sparse_results`、`hyde_results`、`web_results`、`fused_results`、`reranked_results`、`answer`、`citations`、`refused`、`handoff_ticket`、`events`、`status`、`error`。

建议在节点实现前固定 State 字段和节点返回约定；所有外部服务由依赖对象注入，便于 Fake 实现进行单元测试。
