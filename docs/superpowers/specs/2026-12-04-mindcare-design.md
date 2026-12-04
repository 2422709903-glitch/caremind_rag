# MindCare 心语 智能心理咨询问答系统 — 设计文档

日期:2026-12-04
依据:[PRD](../../MindCare_心语_智能心理咨询问答系统_产品需求文档_PRD.md)
参考项目:`D:\AI大模型\rag\Code\edu_rag_project`(FastAPI + 单页 HTML + MySQL/Redis/Milvus + BGE-M3)

## 1. 意图与背景

按 PRD 生成一套基于 RAG 的智能心理咨询问答系统:用户在统一聊天页提问,系统经过
**问候检测 → 危机识别 → 意图识别 → FAQ 三级检索 → RAG 四策略检索(Milvus + BGE-M3)→ 历史拼接 → LLM 生成 → WebSocket 流式输出**
返回带引用来源的回答;配套离线数据入库脚本和管理端。用户已确认按**完整 PRD 范围(A 方案)**实施:用户端 + 离线入库 + 管理端,先用户端、后管理端。

## 2. 目标 / 非目标 / 反目标

**目标**
- 完整实现 PRD 第 2、3 章的问答链路、专项业务、会话管理和管理功能。
- 用户端:PC + 移动端聊天页,流式输出、可中断、来源可追溯、危机优先安全响应。
- 离线入库:FAQ CSV → MySQL(+Redis 预热),知识文档 → 分块 → BGE-M3 → Milvus,可重复执行(幂等更新)。
- 管理端:系统状态监控、FAQ 管理、文档管理、意图类别管理、权限与审计。

**非目标**
- 不做真实咨询师排班 / 订单 / 支付(PRD 第 9 节明确:仅引导,留人工联系入口)。
- 不做本地 Qwen2.5-14B 部署与 LoRA 微调(用 DeepSeek API 等价实现,见 4.2)。
- 不做量表在线答题计分;只做量表资料的检索与解释边界说明。
- 意图识别用本地 BERT 五分类模型(用户指定,见 4.2),不调 LLM API。

**反目标(做成这样即算失败)**
- 危机表达被 FAQ/RAG 普通回答覆盖、或由模型自由编造热线(必须走运营审核的危机资源)。
- 回答无来源却以确定语气给出结论;输出疾病确诊、药物处方或高风险治疗指令。
- 会话串号(用户 A 的上下文进入用户 B 的回答)。
- FAQ 更新后旧答案仍被缓存/索引命中(缓存与索引同步失效)。

## 3. 约束

- 技术栈与参考项目一致:Python(FastAPI + uvicorn)、conda 环境 `edu_rag`、无前端构建链(vanilla HTML/CSS/JS 单页)。
- 基础设施已由工作区 docker-compose.yml 定义,端口固定:Milvus `19531`(Attu `3011`)、Redis `6381`(密码 123456)、MySQL `3312`(库 `mindcare`、用户 `mindcare`/123456)。AGENTS.md 中 3311/smart_vote 为旧配置,本设计以 docker-compose 为准。
- LLM 使用 .env 的 DeepSeek API(OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL=deepseek-flash)。
- 本地模型(参考项目已下载,默认直接指向其路径,见 4.4):BGE-M3(1024 维)、bge-reranker-large(可选)。
- 数据已备好:`data/faq_full.csv`(1940 条,字段 faq_id/question/answer/category/tags/intent/audience/source_type/source_id/review_status/is_crisis_related/frequency_score/license_note)+ `data/MC*.md` 165 篇(案例 MCCASE/知识 MCKNOW/量表 MCSCALE/自助 MCSELF,均带 YAML frontmatter:doc_id/title)。
- 运行时需先启动 Docker Desktop 并 `docker compose up -d`(当前未运行)。

## 4. 方案与技术决策

**方案对比(已在对话中选定 A)**
| | A 完整 PRD 范围(选定) | B 仅用户端 |
|---|---|---|
| 内容 | 用户端 + 离线入库 + 管理端 | 仅问答链路 + 入库 |
| 取舍 | 工作量大,分两阶段交付 | 快,但 PRD 第 3 章验收缺失 |

**4.1 整体架构**:单进程 FastAPI 服务挂全部 HTTP API + WebSocket;静态页 `static/index.html`(聊天)、`static/admin.html`(管理端)。模块分层:`base`(配置/日志)→ `db`(MySQL/Redis 客户端与建表)→ `pipeline`(问答主链路,纯业务逻辑)→ `rag`(向量库/分块/加载器)→ `ingestion`(离线入库脚本)→ `routes.py` + `admin/admin_routes.py`(接口层)。沿用参考项目风格:config.ini + configparser、中文注释、logger 落盘 `logs/app.log`。

**4.2 LLM 生成与意图识别(用户已指定)**:PRD 指定 Qwen2.5-14B,本地部署不现实;**意图识别改用本地 BERT 五分类模型**(用户决定):复用参考项目训练流水线(trainer + bert-base-chinese + `BertForSequenceClassification`),参考项目现成的 `bert_query_classifier` 是二分类(通用知识/专业咨询)不可直接用,故**重新训练五分类**——训练数据直接取 `data/faq_full.csv` 的问题 + intent 标签(情绪疏导 960/咨询服务 412/心理科普 412/测评解读 120/危机干预 36,CSV 词汇映射到 PRD 五意图),危机类样本少(36 条),补充手写危机表述与 `is_crisis_related=1` 样本增强;训练产物存 `models/bert_intent_classifier`,运行期本地加载,零 API 延迟。**LLM 生成**用 .env 的 DeepSeek API(OpenAI 兼容),`stream=True` 流式;`LLM_MODEL=deepseek-flash` 保持原样,构建期冒烟测试验证模型名与流式支持,无效则回退 `deepseek-chat` 并写入 README。

**4.3 危机识别双保险**:PRD 要求危机意图最高优先级、不得被普通检索覆盖。实现两层:① 意图识别前先做**规则关键词扫描**(配置化词表:自杀/自伤/轻生/不想活等),命中立即走危机路径,零延迟;② BERT 意图分类若输出危机干预同样走危机路径。危机响应为**固定模板 + MySQL `crisis_resources` 表**中运营审核过的资源(按地区),模型不参与生成,每次触发写审计日志。

**4.4 Embedding 与检索(用户已指定:混合检索 + 重排)**:本地 BGE-M3(milvus-model `BGEM3EmbeddingFunction`)**同时生成 1024 维稠密向量与稀疏向量**,Milvus 混合检索(参考项目同款:`AnnSearchRequest` 稠密/稀疏两路 + `WeightedRanker(0.7, 1.0)`,召回 20 条),再用本地 **bge-reranker-large 精排取 Top-5**(满足 PRD 默认 Top-K=5,召回数/精排数配置化)。模型路径写入 config.ini,默认指向参考项目已下载好的 `D:\AI大模型\rag\Code\edu_rag_project\rag_qa\models` 下的 bge-m3 与 bge-reranker-large,可复制到项目 `models/` 后改配置。Milvus 使用 default database、集合名 `mindcare_kb`。

**4.5 文档解析与分块(父子块,用户指定)**:PRD 提 MinerU,但 conda 环境未装且依赖重、实际数据源为 .md(带 frontmatter)+ 编译版 docx/pdf。解析层做成可插拔:md 原生解析;docx 用 python-docx;pdf 用 PyMuPDF(参考项目同款);MinerU 留接口后续替换。分块采用参考项目的**父子块方案**:先按标题切段,父块 1200 字/重叠 50(供大模型上下文的完整段落),子块 300 字/重叠 50(向量检索单元),子块携带 parent_id/parent_content,检索命中子块后归并唯一父块给生成。

**4.6 FAQ 三级检索链**:Redis 精确缓存(key `faq:answer:{规范化问题}`,导入时按 frequency_score 预热高频)→ MySQL 精确匹配 question → BM25(rank_bm25 + jieba 分词 + 停用词,softmax 归一)。BM25 索引在内存中构建,问题列表与分词结果缓存在 Redis,FAQ 变更时失效缓存重建。命中返回标准答案 + 来源(faq_id/来源/审核状态)。**阈值实测校准**:本语料 1940 条 FAQ 高频词重叠严重,softmax 峰值近精确命中仅 0.51,故阈值定为 **0.2**(近似命中 ≥0.36、弱相关 ≤0.09、无关 ≤0.03,分界安全);FAQ 语料增长(PRD 规划 3 万条)时需重新校准。

**4.7 RAG 四策略**:LLM 策略选择器(参考项目 prompt 改造为心理场景,新增"Backtrack 必须结合最近 5 轮历史补全指代"):Direct 直接检索;HyDE 生成假设答案再检索;SubQuery 拆子查询分别检索去重;Backtrack 结合历史补全上下文后检索。检索 Top-K=5,按 `audience`(public/professional)和 `category` 过滤;检索为空降级为澄清/未覆盖话术,不编造。

**4.8 流式与中断**:WebSocket `/ws/chat`。客户端发 `{session_id, question}`;服务端依次推 `intent` → `token`(增量)→ `sources` → `done`(完整回答)/ `error`;客户端可发 `{"type":"stop"}` 中断。回答完成后落库 MySQL(完整回答 + sources + intent)。前端显示连接状态,断线可重连重发。

**4.9 权限**:聊天页提供身份切换(来访者 / 专业咨询师,默认来访者),作为 `audience` 过滤条件,取值为 `public` / `counselor`(与数据字段一致)——案例类内容仅咨询师身份可见,公众内容两者可见(PRD 3.5)。管理端独立登录(`admin_users` 表,sha256 加盐),登录 token 存 Redis 带 TTL,管理接口校验;审计写入 `audit_logs`(FAQ/文档变更、审核、危机触发、登录)。

## 5. 目录结构

```
MindCare AI/
├── app.py                  # FastAPI 入口(挂路由 + WebSocket + 静态页)
├── main.py                 # QASystem CLI 调试入口(参考 main_v2.py)
├── helper.py               # DeepSeek 调用:call_llm / stream_llm
├── config.ini              # mysql/redis/milvus/embedding/retrieval/app 配置
├── requirements.txt
├── README.md               # 启动步骤、入库步骤、验收清单(对应 PRD 第 8 节)
├── base/                   # config.py(Config 类) / logger.py
├── db/
│   ├── init_db.py          # 建库建表 + 种子数据(危机资源/意图类别/默认管理员)
│   ├── mysql_client.py     # 会话/消息/FAQ/文档/审计/危机资源/意图类别 CRUD
│   └── redis_client.py     # FAQ 缓存 + admin token
├── pipeline/
│   ├── qa_pipeline.py      # 主链路编排(问候→危机→意图→FAQ链→RAG→生成),含流式版
│   ├── greeting.py         # 问候/感谢规则(PRD 2.2.1)
│   ├── crisis.py           # 危机关键词扫描 + 危机资源响应(PRD 2.3.4)
│   ├── intent.py           # 本地 BERT 五类意图识别(PRD 2.2.2)
│   ├── faq_chain.py        # Redis→MySQL→BM25(PRD 2.2.3)
│   ├── strategy.py         # 四策略选择 + 查询改写(PRD 2.2.4)
│   ├── generator.py        # 历史拼接(5轮)+ 意图化系统提示词 + 流式生成(PRD 2.2.6/2.2.7)
│   └── prompts.py          # 全部提示词(含心理健康边界、量表解释边界)
├── rag/
│   ├── embedder.py         # BGE-M3 编码封装
│   ├── vector_store.py     # Milvus 建集合/写入/删除/检索(过滤)(PRD 2.2.5)
│   ├── chunker.py          # 中文语义分块
│   └── document_loader.py  # md/docx/pdf 加载器
├── ingestion/
│   ├── import_faq.py       # CSV→MySQL(校验/去重)+ Redis 预热(PRD 6.2)
│   └── ingest_documents.py # 文档→解析→分块→向量→Milvus + MySQL 元数据(PRD 6.3)
├── admin/
│   └── admin_routes.py     # 管理端 API(PRD 第 3 章)
├── routes.py               # 用户端 HTTP API + WebSocket
├── static/
│   ├── index.html          # 聊天页(流式/会话/停止/来源/危机样式/身份切换)
│   └── admin.html          # 管理端(监控/FAQ/文档/意图/审计)
├── scripts/
│   ├── train_intent_classifier.py  # BERT 五分类训练(复用参考项目 trainer,数据来自 FAQ CSV)
│   └── test_pipeline.py    # 链路冒烟测试
├── models/                 # 训练产物 bert_intent_classifier;bge-m3/reranker 复用参考路径(配置可改)
├── data/                   # 已有,不动
├── docs/  logs/  volumes/  # 已有
```

## 6. 数据库设计(MySQL,库 mindcare)

- `sessions(id VARCHAR(36) PK, title, created_at, updated_at)` — 会话;首条问题前 30 字作标题。
- `messages(id PK, session_id, role ENUM(user/assistant), content TEXT, sources TEXT(JSON), intent VARCHAR(20), created_at, INDEX(session_id, created_at))` — 消息;最近 5 轮上下文与历史展示均查此表。
- `faq(faq_id UNIQUE, question, answer, category, tags, intent, audience, source_type, source_id, review_status, is_crisis_related, frequency_score, license_note, created_at, updated_at)` — 对齐 faq_full.csv 字段;检索仅用 `review_status='approved'`。**审核策略(用户已定)**:入库脚本对合成数据(`source_type` 为 synthetic_ai/synthetic_original)自动置 `review_status='approved'`,演示即开即用;真实数据仍走管理端人工审核。
- `documents(doc_id UNIQUE, title, category, audience, file_path, version, review_status, index_status, chunk_count, created_at, updated_at)` — 文档元数据与索引状态;合成文档入库同样自动 approved,审核状态变更时联动向量:非 approved 按 doc_id 删除向量,approved 重新入库。
- `crisis_resources(region, name, contact, note, verified_at, is_active)` — 危机热线/机构,运营审核维护。**种子策略(用户已定)**:预置全国公开热线(12356 全国统一心理援助热线、北京心理危机研究与干预中心 010-82951332、希望24热线 400-161-9995),全部标"待运营核验";v1 仅"全国"地区;表为空时危机话术降级为通用提示(联系当地急救/信任的人),模型不参与生成(PRD:不得模型编造)。
- `intent_categories(code UNIQUE, name, description, priority, is_active)` — 五类意图配置化(PRD 3.4/7.4);种子:情绪疏导/心理测试/咨询预约/危机干预(最高优先级)/心理健康。
- `admin_users(username UNIQUE, password_hash, role ENUM(admin/operator), created_at)` — 种子管理员 admin / admin123(README 提示修改)。
- `audit_logs(operator, action, target, detail, created_at)`。

## 7. Milvus 设计

集合 `mindcare_kb`(default database):`id VARCHAR PK`(子块 id,幂等 upsert)、`text VARCHAR(65535)`(子块文本)、`dense_vector FLOAT_VECTOR(1024)`、`sparse_vector SPARSE_FLOAT_VECTOR`、`doc_id/title/category/audience/chunk_index/source_type/review_status` + 父子块字段 `parent_id/parent_content/parent_index`。索引:dense IVF_FLAT/IP(nlist 128)、sparse SPARSE_INVERTED_INDEX/IP(参考项目同款)。检索:子块稠密+稀疏混合检索(`WeightedRanker(0.7, 1.0)`,召回 20)→ 按 parent_id 归并唯一父块 → bge-reranker-large 对父块精排,**精排分数(sigmoid)低于 0.3 的视为无关丢弃**(原始 IP 分无关内容也 ~0.5,无区分度;实测无关 0.0、相关 ≥0.56),全部不达标返回空 → 降级话术 → **Top-5 父块用于生成**;过滤表达式按 `category`(意图对应知识库类型)、`audience` 与 `review_status='approved'`;按意图类别召回为空时放宽到该身份可见的全部已审核类别再试一次。删除/重索引按 `doc_id` 过滤整批删后重灌,避免旧版本向量残留(PRD 6.3);审核状态改为非 approved 时删除向量,恢复 approved 时重索引。

**意图 → 知识库类别映射(我的决定,配置化存储,可运营调整)**:

| 意图 | 检索类别(visitor) | 咨询师身份追加 |
| --- | --- | --- |
| 情绪疏导 | self_help_tools + mental_health_knowledge | + supervision_cases |
| 心理测试 | psychological_scales | — |
| 心理健康 | mental_health_knowledge + self_help_tools | — |
| 咨询预约 / 危机干预 | 不进 RAG(走引导/危机路径) | — |

案例库(supervision_cases)仅 `audience=counselor` 可见(PRD 3.5),与数据 frontmatter 的 `audience=counselor` 一致;frontmatter 的 `access_level` 字段不参与过滤。过滤结果为空时,先放宽到该意图全部已审核公开类别再判"未覆盖",避免过度过滤。

## 8. 问答主链路(PRD 2.2 流程,顺序固定)

1. **危机扫描**(最高优先级,先于一切):关键词命中 → 危机固定模板 + crisis_resources 资源 + 审计日志,结束。
2. **问候检测**:规则命中 → 固定友好回复(不调 LLM),落库,结束。
3. **意图识别**:本地 BERT 五分类模型输出五类之一;危机干预 → 同上危机路径;其余四类先走第 4 步 FAQ 链——**咨询预约意图也先查 FAQ**(咨询流程/费用/准备类问题有标准答案,412 条咨询类 FAQ 不能被预约路由拦截),FAQ 未命中时预约意图 → 预约引导话术 + 人工联系方式(PRD 9:暂不接排班系统),结束;其余三类继续 RAG。
4. **FAQ 链**:Redis 精确 → MySQL 精确 → BM25(阈值 0.85);命中 → 标准答案 + 来源,落库,结束。
5. **RAG**:策略选择(Direct/HyDE/SubQuery/Backtrack,Backtrack 带 5 轮历史)→ 查询改写 → BGE-M3 → Milvus Top-5(意图→类别、身份→audience 过滤)→ 无结果降级话术。
6. **生成**:系统提示词(心理健康边界:不诊断/不处方/不做高风险治疗指令/基于检索证据/未覆盖要明说;按意图附加:情绪疏导=支持性语气,心理测试=解释边界提示)+ 最近 5 轮历史 + 检索上下文 + 当前问题 → DeepSeek 流式输出。
7. **落库**:完整回答 + sources + intent 写入 messages;异常一律友好降级文案,不暴露内部错误。

## 9. 离线入库(PRD 第 6 章)

- `import_faq.py`:读 `data/faq_full.csv`(utf-8-sig)→ 校验(空值/分类合法性;`intent` 字段采用 CSV 自身词汇 咨询服务/情绪疏导/测评解读/心理科普/危机干预,不与意图类别表互相校验,两者对应关系在 README 注明)→ 按 faq_id 去重 upsert → 合成数据自动置 `review_status='approved'` → 按 frequency_score 预热 Redis → 失效 BM25 缓存。可重复执行。
- `ingest_documents.py`:遍历 `data/MC*.md`(frontmatter 9 字段,`collection` 映射为 Milvus `category`,`audience` 取值 public/counselor;docx/pdf 同类支持)→ 清洗 → 父子分块(父 1200/子 300/重叠 50)→ BGE-M3 → Milvus upsert(子块 id=md5(doc_id#父序#子序) 幂等,携带 parent_id/parent_content)→ documents 表(index_status=indexed,合成数据自动 approved)。带 `--doc-id` 单文档重索引与删除清理。

## 10. 接口一览

- 页面:`GET /`(聊天页)、`GET /admin`(管理端)。
- 会话:`POST /api/create_session`、`GET /api/sessions`、`GET /api/history/{session_id}`、`DELETE /api/history/{session_id}`(PRD 2.1.2)。
- 问答:`WS /ws/chat`(流式,主通道)、`POST /api/query`(非流式兜底/联调)。入参:{question, session_id, audience}。
- 管理端(登录校验):`POST /api/admin/login`;FAQ CRUD + 审核;`GET/POST /api/admin/documents`(上传 md、重索引、删除);`GET /api/admin/status`(MySQL/Redis/Milvus/LLM 健康);`GET/PUT /api/admin/intents`;`GET /api/admin/audit`。
- 健康:`GET /health`。

## 11. 实施阶段

- **阶段 1 用户端(先交付)**:base/db/helper → pipeline 全链路 → rag + ingestion(链路依赖数据)→ routes + WebSocket + static/index.html → test_pipeline 冒烟 → README 验收清单。
- **阶段 2 管理端**:admin_routes + static/admin.html + 审计接入 + 验收补全。

## 12. 留给实现者的决定(小项)

- 具体提示词措辞、CSS 视觉细节、日志文案。
- 危机关键词表的初始词量(不少于 15 个,覆盖自伤/自杀常见表述)。
- BM25 停用词表复用参考项目 `cn_stopwords.txt`(复制到本项目中)。
- README 中的验收操作步骤与示例问题(对齐 PRD 第 8 节各条)。
- 禁止照搬参考项目 bm25_search.py 中的演示用 `time.sleep(5)`(PRD 5.2 要求 FAQ 命中 ≤ 2 秒)。
- 已确定的构建期校验:DeepSeek 模型名与流式支持(无效则回退 deepseek-chat)。
- BERT 五分类训练数据生成:FAQ CSV 问题 + intent 映射(咨询服务→咨询预约、测评解读→心理测试、心理科普→心理健康)+ 危机类手写增强样本;训练脚本沿用参考项目 Trainer 模式,训练前打印各类样本数并做 80/20 划分。
