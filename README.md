# 旅游领域智能客服系统

基于 **MinerU 在线文档转换 + BGE-M3 稠密/稀疏向量 + Milvus 混合检索 + HyDE + 百炼 WebSearch MCP + RRF + qwen3-rerank + DashScope LLM** 的旅游智能客服系统，沿用上个项目 `konwledge_base_1015` 的技术路线。

## 功能

- **文件导入解析页**（`/`）：上传 PDF / Word(docx/doc) / PPTX / XLSX / Markdown / TXT / 图片；非 Markdown 文档经 MinerU 在线 API 统一转为 Markdown；VL 模型生成图片摘要并上传 MinIO；标题切分 + 长切/短合；旅游实体识别写入 `kb_entities`；BGE-M3 向量化写入 Milvus `kb_chunks`；页面实时展示节点进度。
- **客服会话页**（`/chat`）：
  - 知识咨询：多路召回（常规混合检索 + HyDE + Web 搜索）→ RRF → 重排 → 带 `[1][2]` 引用来源生成答案；资料不足/不相关时拒答并引导转人工；展示回答中的图片。
  - 陪聊：旅游助手人设自然回复（无 LLM 时模板兜底），不编造业务事实。
  - 多轮对话：MongoDB 保存历史，支持追问改写（指代消解）、页面刷新后恢复历史、清空会话。
  - 人工转接：用户主动要求 / 投诉 / 负面情绪 / 连续拒答 ≥2 次触发，创建工单、生成转接摘要并附完整对话；坐席通过 `/api/handoffs/*` 接口（Swagger `/docs`）接单、回复、关闭。

## 快速启动

```bash
cd E:\projects\travel_customer_service
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # 填入真实 Key 与服务地址（当前项目 .env 已配置）
python scripts/check_env.py   # 检查 Milvus/MongoDB/MinIO/MinerU/BGE/LLM 配置
uvicorn main:app --host 0.0.0.0 --port 8000
```

访问：

- 文件导入解析页：http://localhost:8000/
- 客服会话页：http://localhost:8000/chat
- Swagger 接口文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

首次使用先导入示例知识（或直接在页面 `/` 上传文档）：

```bash
python scripts/seed_kb.py
python scripts/smoke_test.py
```

## 目录结构

```
config/                         配置（lm / embedding / milvus / minio / mineru / reranker / mcp / app）
processor/import_processor/     导入管线：a 入口 → b MinerU转MD → c 图片摘要/MinIO → d 切分 → e 实体识别 → f BGE-M3 → g 写入Milvus
processor/query_processor/      检索管线：a 路由/实体对齐/改写 → b 混合检索 / c HyDE / d Web MCP → e RRF → f 重排 → g 答案；h 转人工；i 陪聊
processor/query_processor/prompt/  Prompt 模板
utils/                          模型/存储/SSE/任务/MCP/日志工具
web/api/                        FastAPI 路由（导入、会话、工单）
web/page/                       upload.html 与 chat.html
seeds/                          示例旅游知识文档
scripts/                        check_env.py / seed_kb.py / smoke_test.py
tests/                          pytest 单元与接口测试
docs/                           ARCHITECTURE.md / PROJECT_TREE.md / screenshots
```

## 主要接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 公开极简健康检查（不暴露内部依赖信息） |
| GET | `/health` | 组件配置与连通性（需管理员 `X-API-Key`） |
| GET | `/api/auth/me` | 当前用户身份（普通用户首次访问签发匿名身份 Cookie） |
| POST | `/api/sessions` | 为当前用户创建会话（服务端生成 session_id 并绑定归属） |
| POST | `/api/upload` | 多文件上传，返回 `task_ids`（需管理员 Key） |
| GET | `/api/status/{task_id}` | 导入任务节点进度（需管理员 Key） |
| GET | `/api/documents` | 文档任务列表（需管理员 Key） |
| POST | `/api/kb/search` | 检索调试（需管理员 Key，只检索不生成） |
| POST | `/api/chat` | 对话（`stream=true` 走 SSE，`stream=false` 直接返回；仅本人会话） |
| GET | `/api/stream/{session_id}` | SSE 事件流（delta / citations / handoff / final / error；仅本人会话） |
| GET / DELETE | `/api/history/{session_id}` | 读取 / 清空会话历史（仅本人会话） |
| POST | `/api/sessions/{session_id}/handoff` | 页面按钮触发转人工（仅本人会话） |
| GET | `/api/handoffs` | 工单列表（需坐席 Key） |
| POST | `/api/handoffs/{ticket_id}/accept` | 坐席接单（需坐席 Key） |
| POST | `/api/handoffs/{ticket_id}/messages` | 坐席回复（需坐席 Key，仅本人已接工单） |
| POST | `/api/handoffs/{ticket_id}/close` | 关闭工单（需坐席 Key，仅本人已接工单） |
| GET/POST | `/api/kg/*` | 知识图谱（需管理员 Key） |

## 用户权限（`.env` 配置）

- **普通用户**：无需登录。首次访问 `/api/auth/me` 或任何普通用户接口时，后端签发 HMAC 签名的 HttpOnly Cookie（`AUTH_COOKIE_NAME`）作为匿名身份；会话 id 由 `POST /api/sessions` 生成并绑定到该身份，chat / stream / history / handoff 均校验会话归属，其他用户访问返回 404。
- **人工坐席**：请求头 `X-API-Key: <AGENT_API_KEY>`，可访问 `/api/handoffs/*`；`agent_id` 以凭证身份（`AGENT_ID`）为准，忽略请求体伪造；只能操作未分配或分配给自己的工单。
- **知识库管理员**：请求头 `X-API-Key: <ADMIN_API_KEY>`，可访问上传/文档/检索调试/知识图谱/健康详情；上传页与图谱页在 401/403 时会提示输入管理员密钥。
- **开关**：`AUTH_ENABLED=false` 可临时关闭全部鉴权（测试默认关闭）；`AUTH_SECRET` 务必改为随机长串；HTTPS 部署时设 `AUTH_COOKIE_SECURE=true`；`CORS_ORIGINS` 配置允许跨域的前端来源（逗号分隔）。
- **本地 .env**：已自动生成 `AUTH_SECRET / ADMIN_API_KEY / AGENT_API_KEY`，查看 `.env` 即可拿到密钥；Swagger `/docs` 右上角 Authorize 可填入 `X-API-Key` 调试坐席/管理员接口。

## 配置说明（.env）

关键项：`OPENAI_API_KEY / OPENAI_API_BASE / LLM_DEFAULT_MODEL / VL_MODEL`、`BGE_M3_PATH / BGE_DEVICE / BGE_FP16`、`MILVUS_URL / CHUNKS_COLLECTION / ENTITY_NAME_COLLECTION`、`MONGO_URL / MONGO_DB_NAME`、`MINIO_ENDPOINT / MINIO_BUCKET_NAME / MINIO_IMG_DIR`、`MINERU_API_TOKEN / MINERU_BASE_URL`、`TEXT_RERANK_MODEL / TEXT_RERANK_INSTRUCT`、`MCP_DASHSCOPE_BASE_URL / WEB_SEARCH_ENABLED`。

**向量化说明**：只使用本地 BGE-M3（`pymilvus.model.hybrid.BGEM3EmbeddingFunction`），一次前向同时生成 dense(1024) + sparse 向量，与上个项目一致；需要安装 `requirements.txt` 中的 `pymilvus-model`/`FlagEmbedding`/`torch` 并配置 `BGE_M3_PATH`；若 `.env` 配置 `BGE_DEVICE=cuda:0` 但当前 torch 为 CPU 版，客户端会自动降级为 CPU 推理并关闭 fp16。

> `.env` 含密钥，已被 `.gitignore` 忽略，不随代码提交；提交物只包含代码、`requirements.txt` 与 `docs/screenshots/` 测试截图。

## 测试

```bash
pytest -q
```
