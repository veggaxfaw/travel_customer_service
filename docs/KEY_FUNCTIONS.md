# 项目节点关键函数草案

> 本文根据当前架构规划关键函数职责与接口，供实现前评审。函数名为建议命名；目前代码尚未实现，后续可按实际模块微调。统一使用 `async` 的外部 I/O 函数（数据库、网络、模型调用），纯文本处理保持同步。

## 1. 应用入口与配置

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `app/main.py` | `create_app()` | 创建 FastAPI 应用、注册生命周期和中间件、挂载路由及静态页面 |
| | `lifespan(app)` | 初始化数据库/存储依赖，关闭时释放资源 |
| `app/config.py` | `load_settings()` | 读取并校验 `.env`，提供默认值 |
| | `get_settings()` | 缓存并返回全局配置对象 |

## 2. API 路由

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `app/api/health.py` | `get_health()` | 返回服务与 LLM、向量库、文件存储等组件状态 |
| `app/api/documents.py` | `upload_document(file)` | 校验请求并委托文档服务创建导入任务 |
| | `list_documents(...)` / `get_document(doc_id)` | 分页列出文档、读取文档状态和详情 |
| | `reprocess_document(doc_id)` / `delete_document(doc_id)` | 重新导入或删除文档及关联数据 |
| | `search_knowledge(request)` | 调用检索服务并返回调试命中结果 |
| `app/api/chat.py` | `chat(request)` | 处理非流式对话请求 |
| | `chat_stream(request)` | 以 SSE 发送 meta、回答片段、引用、转人工状态和结束事件 |
| `app/api/sessions.py` | `get_session(session_id)` | 返回会话状态、消息和必要摘要 |
| | `end_session(session_id)` / `request_handoff(session_id)` | 结束会话或由用户主动转人工 |
| `app/api/handoff.py` | `list_handoffs(...)` | 查询工单列表和状态 |
| | `accept_handoff(ticket_id)` / `reply_handoff(ticket_id, request)` | 接单并发送坐席回复 |
| | `close_handoff(ticket_id, request)` | 关闭工单并记录处理结果 |

## 3. Schema 模型

`app/schemas/` 以 Pydantic 模型为主，无需业务函数。建议定义 `DocumentUploadResponse`、`DocumentStatusResponse`、`ChatRequest`、`ChatResponse`、`ChatEvent`、`Citation`、`SessionResponse`、`MessageItem`、`HandoffCreate/Reply/CloseRequest`、`HandoffResponse`，并用字段校验器约束空消息、分页参数和状态值。

## 4. 业务服务

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `app/services/document_service.py` | `create_document_upload(file)` | 保存上传文件、校验哈希去重并创建文档记录 |
| | `process_document(doc_id)` | 调用导入管线并更新处理中/完成/失败状态 |
| | `get_document(doc_id)` / `list_documents(filters)` | 查询文档信息 |
| | `reprocess_document(doc_id)` / `delete_document(doc_id)` | 重新处理或清理文件、块及向量 |
| `app/services/chat_service.py` | `send_message(request)` | 调用对话编排器、保存用户及助手消息 |
| | `stream_message(request)` | 将编排器结果转换为 SSE 事件流 |
| | `search_knowledge(request)` | 执行仅检索流程，供调试页使用 |
| `app/services/handoff_service.py` | `create_ticket(session_id, reason)` | 生成转人工摘要并创建工单 |
| | `accept_ticket(ticket_id, agent_id)` | 校验状态并分配坐席 |
| | `add_agent_message(ticket_id, content)` | 保存坐席回复并同步会话 |
| | `close_ticket(ticket_id, resolution, resume_bot)` | 关闭工单并按需恢复机器人 |

## 5. 对话核心与会话辅助

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `app/core/orchestrator.py` | `handle_turn(session_id, message)` | 读取上下文、路由意图、分发问答/陪聊/转人工并持久化结果 |
| | `stream_turn(session_id, message)` | 以事件形式产出流式回答及引用 |
| `app/core/router.py` | `route_intent(message, history)` | 返回 `kb_qa/chitchat/human/complaint/other` 及置信度 |
| `app/core/prompts.py` | `build_answer_prompt(question, contexts)` | 组装受知识片段约束的回答提示 |
| | `build_rewrite_prompt(...)` / `build_summary_prompt(...)` | 构造问题改写和会话摘要提示 |
| `app/core/guardrails.py` | `validate_citations(answer, citations)` | 检查答案引用编号是否存在且有效 |
| | `should_refuse(answer, hits, threshold)` | 判断证据不足时是否拒答 |
| | `sanitize_user_input(text)` | 规范输入并过滤不适合进入提示词的内容 |
| `app/core/chitchat.py` | `respond_chitchat(message, history)` | 生成陪聊回复；模型不可用时返回模板兜底 |
| `app/dialogue/history.py` | `load_recent_messages(session_id, limit)` | 读取最近消息 |
| | `build_context(messages, summary)` | 组合摘要和最近轮次作为模型上下文 |
| `app/dialogue/summary.py` | `summarize_if_needed(session_id)` | 超出上下文阈值时生成并保存滚动摘要 |
| `app/dialogue/handoff.py` | `should_handoff(intent, message, session)` | 判断投诉、明确请求或连续拒答等转接条件 |
| | `build_handoff_summary(session_id)` | 生成工单摘要及必要对话记录 |

## 6. 基础设施适配

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `app/infra/db.py` | `get_connection()` / `init_db()` | 获取数据库连接并创建表结构 |
| | `execute(query, params)` / `transaction()` | 统一执行 SQL 和事务管理 |
| `app/infra/storage.py` | `save_file(name, content)` / `read_file(path)` | 保存和读取原文件、Markdown |
| | `delete_file(path)` / `get_file_url(path)` | 删除文件或生成可访问地址 |
| `app/infra/vector_store.py` | `upsert_chunks(chunks)` / `delete_document_vectors(doc_id)` | 写入或清除文档向量 |
| | `search_vectors(vector, top_k, filters)` | 按向量及城市/分类等元数据检索 |
| `app/infra/embedder.py` | `embed_text(text)` / `embed_texts(texts)` | 单条或批量文本向量化，支持配置的降级实现 |
| `app/infra/llm.py` | `generate(messages, ...)` / `stream(messages, ...)` | 统一封装模型生成、流式输出、超时和错误处理 |
| `app/infra/mineru.py` | `submit_conversion(file_path)` | 提交 MinerU 转换任务 |
| | `wait_conversion(task_id)` / `download_markdown(task_id)` | 轮询任务并获取 Markdown 结果 |
| `app/infra/logging.py` | `configure_logging()` / `get_logger(name)` | 配置结构化日志与请求关联信息 |
| | `redact_sensitive(data)` | 对日志中的密钥、个人信息做脱敏 |

## 7. 文档导入管线

执行顺序为 `01 → 02 → 03 → 05 → 04`。建议各节点接受并返回共享的 `ImportState`，错误写入状态并由编排层更新文档状态。

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `processor/import_data/01_receive_file.py` | `validate_file(file_info, settings)` | 校验扩展名、MIME、大小和文件名 |
| | `compute_file_hash(content)` / `receive_file(...)` | 计算哈希、判重并保存原文件 |
| `02_mineru_to_markdown.py` | `convert_to_markdown(state, converter)` | Markdown/TXT 直通，其他格式交给 MinerU 转换 |
| `03_parse_document.py` | `normalize_markdown(markdown)` | 清理空白、页眉页脚及格式噪声 |
| | `extract_document_metadata(markdown, filename)` | 提取标题及可识别元数据 |
| `05_split_document.py` | `split_by_structure(markdown, options)` | 按标题/段落/表格做结构感知切分及重叠 |
| | `attach_chunk_metadata(chunks, document)` | 写入块序号、标题路径、城市和分类等元数据 |
| `04_embed_and_store.py` | `embed_chunks(chunks, embedder)` | 批量向量化并处理失败重试 |
| | `store_chunks(doc_id, chunks, vector_store)` | 写入向量及块元数据并返回块数 |
| `main_graph.py` | `run_import_pipeline(state, dependencies)` | 顺序调用节点、处理错误并返回最终状态 |

## 8. 检索与回答管线

节点执行顺序为 `01 → 02 → 03 → 04`，建议共享 `RetrievalState`。

| 文件 | 建议关键函数 | 职责 |
|---|---|---|
| `processor/retrieval/01_receive_question.py` | `normalize_question(text)` | 去除无效空白并校验问题 |
| | `prepare_question_state(request, history)` | 建立检索状态并带入会话上下文 |
| `02_rewrite_and_route.py` | `classify_question(question, history)` | 判断问题类型及是否进入知识检索 |
| | `rewrite_followup(question, history)` | 将追问改写为独立、可检索问题 |
| | `extract_retrieval_filters(question, history)` | 提取城市和知识分类过滤条件 |
| `03_retrieve_vectors.py` | `retrieve_candidates(query, filters, top_k)` | 问题向量化并检索候选块 |
| | `filter_by_score(results, min_score)` / `rerank_results(...)` | 阈值过滤并可选重排 |
| `04_build_answer.py` | `build_context(candidates)` | 为片段分配引用编号并组装上下文 |
| | `generate_grounded_answer(question, context)` | 生成基于检索证据的回答 |
| | `validate_answer_or_refuse(answer, citations)` | 校验引用；证据不足或引用无效时拒答 |
| `main_graph.py` | `run_retrieval_pipeline(request, dependencies)` | 编排节点并返回答案、引用、路由与检索调试信息 |

## 9. 前端、脚本与测试

| 节点 | 建议关键函数/入口 | 职责 |
|---|---|---|
| `web/upload.html` | `uploadFile()`、`refreshDocumentStatus()`、`searchKnowledge()` | 上传文件、轮询状态、查看详情及调试检索 |
| `web/chat.html` | `sendMessage()`、`consumeChatStream()`、`restoreSession()`、`requestHandoff()` | 发送消息、消费 SSE、恢复历史和转人工 |
| `scripts/init_db.py` | `main()` | 初始化数据库及运行目录 |
| `scripts/seed_kb.py` | `main()` | 将 `seeds/` 示例文件导入知识库 |
| `scripts/smoke_test.py` | `main()` | 检查健康、导入、检索和对话接口基本可用性 |
| `tests/conftest.py` | `test_app`、`fake_llm`、`fake_converter` 等 fixtures | 提供隔离数据库、模拟依赖和测试客户端 |
| `tests/unit/*` | 各节点行为测试函数 | 覆盖导入、检索、路由和安全校验边界 |
| `tests/integration/*` | 各 API 流程测试函数 | 覆盖上传到检索、对话和转人工完整流程 |

## 10. 建议的公共状态对象

- `ImportState`：`doc_id`、文件信息/路径、哈希、Markdown、文档元数据、chunks、错误和处理状态。
- `RetrievalState`：原始问题、改写问题、历史、意图、过滤条件、候选块、最终引用、回答、拒答原因和耗时。
- `Citation`：引用编号、`doc_id`、文档标题、章节路径、片段文本及相似度分数。

节点保持输入输出清晰，外部依赖通过参数或依赖容器注入，便于 FakeLLM、FakeConverter 和临时数据库测试。
