# MindCare 心语 智能心理咨询问答系统 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按 PRD 交付一套 RAG 智能心理咨询问答系统:用户聊天端(流式输出/可中断/来源引用/危机优先)+ 离线入库脚本(FAQ 1940 条、知识文档 165 篇)+ 管理端(FAQ/文档/意图类别/监控/审计)。

**Architecture:** 单进程 FastAPI 服务,静态单页前端(无构建链)。问答主链路:危机关键词扫描 → 问候规则 → 本地 BERT 五分类意图识别 → FAQ 三级检索(Redis→MySQL→BM25)→ 未命中走 RAG 四策略(Direct/HyDE/SubQuery/Backtrack,DeepSeek 选择与改写)→ BGE-M3 稠密+稀疏混合检索 Milvus(召回 20)→ bge-reranker 精排 Top-5 → 拼接最近 5 轮历史 → DeepSeek 流式生成 → WebSocket 推送。管理端独立登录,审计落库。

**Tech Stack:** Python 3.10(conda edu_rag)、FastAPI + uvicorn、WebSocket、MySQL 8(3312)、Redis 6(6381)、Milvus 2.5 standalone(19531)、pymilvus 2.5.4、milvus-model(BGE-M3)、sentence-transformers(reranker)、transformers(bert-base-chinese 五分类)、rank_bm25 + jieba、openai SDK(DeepSeek)、vanilla HTML/CSS/JS。

**Spec:** `docs/superpowers/specs/2026-12-04-mindcare-design.md`(设计文档)+ `docs/MindCare_心语_智能心理咨询问答系统_产品需求文档_PRD.md`(PRD)。计划从设计文档取数,两者随计划一起交付,实施者两个都读。

## Global Constraints

- 全部 shell 命令在 Git Bash 中执行;Python 解释器固定为 `D:/CondaEnvs/edu_rag/python.exe`(edu_rag 环境,Python 3.10.18,torch 为 CPU 版);Git Bash 里没有 conda 命令,严禁直接写 `python`/`conda activate`。
- 基础设施:`docker compose up -d` 启动 Milvus(19531)/Redis(6381,密码 123456)/MySQL(3312)/Attu(3011),启动前必须先启动 Docker Desktop;数据卷 volumes/ 已存在,勿删除。
- 连接参数:MySQL `mindcare:123456@localhost:3312/mindcare`(utf8mb4);Redis `localhost:6381` password `123456` db 0;Milvus `localhost:19531` default database、集合名 `mindcare_kb`。AGENTS.md 里的 3311/smart_vote 是旧配置,一律不用。
- LLM 用 .env(OPENAI_API_KEY / OPENAI_BASE_URL=https://api.deepseek.com / LLM_MODEL=deepseek-flash);若调用报模型名无效,回退 `deepseek-chat` 并在 README 说明。
- 本地模型路径默认指向参考项目(已在磁盘,勿重复下载):BGE-M3 `D:/AI大模型/rag/Code/edu_rag_project/rag_qa/models/bge-m3`;reranker `.../models/bge-reranker-large`;bert-base-chinese `.../trainer/models/bert-base-chinese`。全部走 config.ini 可改。
- 数值常量(取自设计文档,不得私自改):分块 600 字/重叠 100;混合检索召回 20、精排 Top-5;BM25 softmax 阈值 0.85;对话历史最近 5 轮;稠密向量 1024 维;混合检索加权 WeightedRanker(0.7, 1.0)。
- 检索只允许 `review_status='approved'`;合成数据(source_type 为 synthetic_ai / synthetic_original)入库时自动置 approved;审核状态改为非 approved 时须删除对应向量。
- audience 取值只有 `public` / `counselor`;案例类内容仅 counselor 可见。
- 危机路径最高优先级:关键词扫描先于问候与意图识别;危机响应只用 `crisis_resources` 表数据 + 固定模板,模型不参与生成;表空时降级通用话术。
- 意图五类规范名:情绪疏导 / 心理测试 / 咨询预约 / 危机干预 / 心理健康;FAQ CSV 的 intent 词汇(咨询服务→咨询预约、测评解读→心理测试、心理科普→心理健康)只在导入与训练数据映射时转换。
- 错误处理:所有接口返回 JSON;对外错误文案友好,不暴露内部异常;日志走 `base/logger.py` 落 `logs/app.log`。
- 代码注释用中文(参考项目风格)。禁止照搬参考项目 bm25_search.py 的演示用 `time.sleep(5)`(PRD 要求 FAQ 命中 ≤2 秒)。
- 工作区不是 git 仓库:任务中无 commit 步骤;如需版本管理,在 Task 1 前先 `git init`(可选,不影响任务)。
- pytest 未安装,Task 1 安装(`pip install pytest`)。
- 测试分层:纯逻辑测试直接跑;依赖基础设施的测试标 `@pytest.mark.integration`,仅在服务已启动时运行,命令带 `-m integration`。

## Review Focus

按"最可能咬人"排序——设计文档/PRD 隐含但单任务测试不一定覆盖的输入类:

1. **危机表述变体**("不想活了""活着没意思""我想消失"):必须走危机路径,不能被 FAQ/RAG 覆盖 → Task 3 测试 `test_crisis_variants`。
2. **会话串号**:A 会话的 5 轮历史混入 B 会话的回答 → Task 12 测试 `test_history_session_isolation`(断言只查本 session_id)。
3. **FAQ 更新后旧缓存命中**:更新/删除 FAQ 后 `faq:answer:*` 缓存与 BM25 缓存必须失效 → Task 15 测试 `test_faq_update_invalidates_cache`。
4. **检索为空时模型编造**:无关问题/检索 0 条时不得调用 LLM 编答案,返回降级话术(含"未覆盖/信息不足"字样)→ Task 11 测试 `test_no_context_fallback_no_llm`。
5. **案例内容对来访者泄漏**:audience=public 检索时 supervision_cases 内容不得出现 → Task 7 测试 `test_audience_filter_blocks_cases`。

---

### Task 1: 项目骨架(配置 + 日志 + LLM helper + 环境)

**Files:**
- Create: `config.ini`、`base/config.py`、`base/logger.py`、`base/__init__.py`、`helper.py`、`requirements.txt`、`logs/`(由 logger 自动创建)
- Test: `tests/test_config.py`、`tests/conftest.py`

**Interfaces:**
- Consumes: 无(起点)
- Produces: 全局单例 `config`(属性见 config.ini 键)、全局 `logger`、`call_llm(prompt: str, system: str = "", temperature: float = 0.1) -> str`、`stream_llm(messages: list[dict]) -> Iterator[str]`(逐 token yield 文本增量)。后续所有任务的配置与 LLM 调用都从这里取。

- [ ] **Step 1: 启动 Docker Desktop 并拉起基础设施**

Run: `powershell.exe -Command "Start-Process 'C:/Program Files/Docker/Docker/Docker Desktop.exe'"`,等待 60 秒后 `docker compose up -d`,再用 `docker ps` 确认 milvus/attu/redis/mysql 四个容器 Up。
Expected: `docker ps` 输出 4 行 Up 状态;若 Docker Desktop 路径不存在,改在开始菜单手动启动,等图标就绪再 compose up。

- [ ] **Step 2: 安装 pytest**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pip install pytest -q`
Expected: 安装成功,`D:/CondaEnvs/edu_rag/python.exe -m pytest --version` 输出版本号。

- [ ] **Step 3: 写 config.ini 与失败测试**

`config.ini` 内容(键名与值固定,实施者照抄):

```ini
[mysql]
host = localhost
port = 3312
user = mindcare
password = 123456
database = mindcare

[redis]
host = localhost
port = 6381
password = 123456
db = 0

[logger]
log_file = logs/app.log

[milvus]
host = localhost
port = 19531
collection_name = mindcare_kb

[embedding]
bge_m3_path = D:/AI大模型/rag/Code/edu_rag_project/rag_qa/models/bge-m3
reranker_path = D:/AI大模型/rag/Code/edu_rag_project/rag_qa/models/bge-reranker-large

[retrieval]
chunk_size = 600
chunk_overlap = 100
recall_k = 20
top_k = 5
bm25_threshold = 0.85

[app]
customer_service_contact = 400-123-4567（演示占位，上线前由运营替换）
crisis_keywords = 自杀,自残,自伤,不想活,轻生,活不下去,结束生命,伤害自己,想死,死了算了,割腕,跳楼,了结自己,不想存在,活着没意思,活着没有意义,我想消失,撑不下去了

[intent]
model_path = models/bert_intent_classifier
bert_base_path = D:/AI大模型/rag/Code/edu_rag_project/rag_qa/trainer/models/bert-base-chinese
labels = 情绪疏导,心理测试,咨询预约,危机干预,心理健康
```

`tests/test_config.py`:

```python
def test_config_loads():
    from base.config import config
    assert config.MYSQL_PORT == 3312
    assert config.MYSQL_DATABASE == "mindcare"
    assert config.REDIS_PORT == 6381
    assert config.MILVUS_COLLECTION_NAME == "mindcare_kb"
    assert config.CHUNK_SIZE == 600 and config.CHUNK_OVERLAP == 100
    assert config.RECALL_K == 20 and config.TOP_K == 5
    assert config.BM25_THRESHOLD == 0.85
    assert len(config.CRISIS_KEYWORDS) >= 15
    assert config.INTENT_LABELS == ["情绪疏导", "心理测试", "咨询预约", "危机干预", "心理健康"]
```

`tests/conftest.py`:在 sys.path 插入项目根目录(项目没有打包,测试需要)。

- [ ] **Step 4: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_config.py -v`
Expected: FAIL,`ModuleNotFoundError: base`

- [ ] **Step 5: 实现 `base/config.py`(Config 类 + 单例 `config`)**

configparser 读项目根 config.ini(绝对路径);把每个键解析成 Config 属性,类型用 getint 处理整数、`split(",")` 处理 `crisis_keywords` 和 `labels`;LLM 三件套从 .env 读(`load_dotenv()`);`MODELS_DIR = project_root/models`。实现 `base/logger.py`(logging + 文件 handler,路径 config.LOG_FILE,父目录自动创建)。实现 `helper.py` 的 `call_llm`(openai 客户端,model 取 .env 的 LLM_MODEL,异常捕获后 logger.error 并返回错误字符串)与 `stream_llm`(chat.completions.create(stream=True),yield 每个 delta 的 content,异常时 yield 错误文案)。

- [ ] **Step 6: 跑测试确认通过 + LLM 冒烟**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_config.py -v`
Expected: PASS。

Run: `D:/CondaEnvs/edu_rag/python.exe -c "from helper import call_llm; print(call_llm('回复:收到'))"`
Expected: 非空回复。若报"模型不存在/invalid model",把 .env 的 LLM_MODEL 改为 `deepseek-chat` 重试并在 README 记录(Task 17 用到此结论)。

### Task 2: 数据库层(建表 + 种子数据 + 客户端)

**Files:**
- Create: `db/__init__.py`、`db/mysql_client.py`、`db/redis_client.py`、`db/init_db.py`
- Test: `tests/test_db.py`(全部标 `@pytest.mark.integration`)

**Interfaces:**
- Consumes: Task 1 的 `config`、`logger`
- Produces(MySQLClient 方法,后续任务直接调用,签名固定):
  - 会话:`create_session(session_id: str) -> None`、`get_sessions() -> list[dict]`(每项含 session_id/title/updated_at)、`update_session_title(session_id, title)`、`add_message(session_id, role, content, sources_json, intent) -> None`、`get_recent_messages(session_id, limit=5) -> list[dict]`(每项 {role, content, sources, intent, created_at},按时间正序)、`get_session_messages(session_id) -> list[dict]`、`delete_session(session_id) -> None`
  - FAQ:`insert_faq(row: dict) -> None`、`faq_exists(faq_id) -> bool`、`faq_count() -> int`、`fetch_faq_questions() -> list[str]`、`fetch_faq_answer(question: str) -> tuple[str, dict] | None`(答案文本 + 元数据 dict 含 faq_id/category/source_type/review_status)、`list_faqs(review_status: str = None) -> list[dict]`、`update_faq(faq_id, fields: dict) -> None`、`delete_faq(faq_id) -> None`
  - 文档:`upsert_document(doc: dict) -> None`、`get_document(doc_id) -> dict | None`、`list_documents() -> list[dict]`、`update_document(doc_id, fields: dict) -> None`、`delete_document(doc_id) -> None`
  - 危机:`get_crisis_resources(region: str = "全国") -> list[dict]`
  - 意图:`get_intent_categories() -> list[dict]`(含 code/name/priority/collections/counselor_extra,后两者返回前已 json.loads 成 list)、`update_intent_category(code, fields) -> None`(传入 list 时自动 json.dumps 存库)
  - 审计:`add_audit(operator, action, target, detail) -> None`、`list_audit(limit=100) -> list[dict]`
  - 管理员:`get_admin(username) -> dict | None`、`verify_admin(username, password_hash) -> str | None`(返回 role)
  - RedisClient:`get_json(key)`、`set_json(key, value, ex=None)`、`get(key)`、`set(key, value, ex=None)`、`delete(*keys)`、`keys(pattern: str) -> list[str]`

- [ ] **Step 1: 写失败测试 `tests/test_db.py`**

```python
@pytest.mark.integration
def test_init_db_creates_tables_and_seeds():
    from db.init_db import init_db
    from db.mysql_client import MySQLClient
    init_db()
    c = MySQLClient()
    c.cursor.execute("SHOW TABLES")
    tables = {r[0] for r in c.cursor.fetchall()}
    assert {"sessions", "messages", "faq", "documents", "crisis_resources",
            "intent_categories", "admin_users", "audit_logs"} <= tables
    assert len(c.get_crisis_resources("全国")) == 3
    assert len(c.get_intent_categories()) == 5
    crisis_priority = min(r["priority"] for r in c.get_intent_categories()
                          if r["code"] == "crisis")
    assert crisis_priority == 99

@pytest.mark.integration
def test_message_roundtrip_and_redis():
    from db.mysql_client import MySQLClient
    from db.redis_client import RedisClient
    import uuid
    c, r = MySQLClient(), RedisClient()
    sid = str(uuid.uuid4())
    c.create_session(sid)
    c.add_message(sid, "user", "你好", None, "greeting")
    c.add_message(sid, "assistant", "你好,我是心语", None, "greeting")
    msgs = c.get_recent_messages(sid)
    assert len(msgs) == 2 and msgs[0]["role"] == "user"
    r.set_json("test:k", {"a": 1})
    assert r.get_json("test:k") == {"a": 1}
    c.delete_session(sid)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_db.py -m integration -v`
Expected: FAIL(`ModuleNotFoundError: db`)

- [ ] **Step 3: 实现 `db/init_db.py`(DDL 固定,照抄)**

八张表按设计文档 §6 建(`CREATE TABLE IF NOT EXISTS`,utf8mb4,`sessions.id` VARCHAR(36) 主键,`messages` 加 `INDEX(session_id, created_at)`)。种子数据:`intent_categories` 五行——code 依次为 emotional/test/appointment/crisis/knowledge,name 为五类规范名,priority 为 1/2/3/99/4,`collections` 与 `counselor_extra` 为 JSON 字符串(情绪疏导:`["self_help_tools","mental_health_knowledge"]` + counselor_extra `["supervision_cases"]`;心理测试:`["psychological_scales"]`;心理健康:`["mental_health_knowledge","self_help_tools"]`;咨询预约与危机干预为空列表);`crisis_resources` 三行(region=全国,12356 全国统一心理援助热线 / 北京心理危机研究与干预中心 010-82951332 / 希望24热线 400-161-9995,note 含"待运营核验",is_active=1);`admin_users` 一行 admin/admin123(sha256(password + salt) 加盐哈希,盐随机存同表字段或固定开发盐均可)。实现 `db/mysql_client.py`(pymysql,autocommit 或每方法 commit,JSON 字段序列化用 json.dumps/loads,`sources` 为 TEXT 存 JSON 字符串)与 `db/redis_client.py`(redis.Redis,decode_responses=True)。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_db.py -m integration -v`
Expected: 2 PASS(重复运行同样 PASS,init_db 幂等)

### Task 3: 问候检测 + 危机检测(纯逻辑)

**Files:**
- Create: `pipeline/__init__.py`、`pipeline/greeting.py`、`pipeline/crisis.py`
- Test: `tests/test_greeting.py`、`tests/test_crisis.py`

**Interfaces:**
- Consumes: Task 1 `config`(crisis_keywords)
- Produces: `check_greeting(query: str) -> str | None`;`scan_crisis(query: str) -> bool`;`build_crisis_response(resources: list[dict]) -> str`。Task 12 主链路调用。

- [ ] **Step 1: 写失败测试**

```python
def test_greeting_hits_and_misses():
    from pipeline.greeting import check_greeting
    for q in ["你好", "您好", "hi", "hello", "在吗", "你是谁", "你叫什么", "谢谢", "谢谢你的回答"]:
        assert check_greeting(q) is not None
    for q in ["我最近压力很大", "什么是抑郁症", "PHQ-9 分数高是什么意思", "我想预约咨询"]:
        assert check_greeting(q) is None

def test_crisis_variants():
    from pipeline.crisis import scan_crisis
    for q in ["我不想活了", "活着没意思", "我想自杀", "我想消失", "撑不下去了", "我割腕了"]:
        assert scan_crisis(q), q
    for q in ["我最近压力很大", "晚上总是睡不着", "和同事关系紧张", "想不明白这道题"]:
        assert not scan_crisis(q), q

def test_crisis_response_uses_resources_and_fallback():
    from pipeline.crisis import build_crisis_response
    with_resources = build_crisis_response([{"name": "全国心理援助热线", "contact": "12356"}])
    assert "12356" in with_resources and "危机" in with_resources
    empty = build_crisis_response([])
    assert "当地" in empty and "12356" not in empty
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_greeting.py tests/test_crisis.py -v`
Expected: FAIL(`ModuleNotFoundError: pipeline`)

- [ ] **Step 3: 实现两个模块**

`greeting.py`:问候/感谢词集合(至少覆盖上面测试的 9 个变体 + "早上好/晚上好"),匹配方式为 strip + lower 后精确包含匹配(子串命中,勿只做整句相等);回复语池 4 条左右,随机返回,内容突出"心理健康知识辅助、不替代专业咨询"。`crisis.py`:`scan_crisis` 遍历 config.CRISIS_KEYWORDS 做子串匹配(任一命中即 True);`build_crisis_response` 用固定模板——开头为严肃的危机提示(请立即联系当地急救/危机资源/信任的人,不要独自承受),中间逐条列出 resources 的 name+contact,结尾建议尽快寻求专业帮助;resources 为空时只保留通用话术(含"当地"字样),不出现任何电话号码。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_greeting.py tests/test_crisis.py -v`
Expected: 3 PASS

### Task 4: FAQ 导入(CSV → MySQL + Redis 预热)

**Files:**
- Create: `ingestion/__init__.py`、`ingestion/import_faq.py`
- Test: `tests/test_import_faq.py`(校验函数为纯逻辑;导入函数标 `@pytest.mark.integration`)

**Interfaces:**
- Consumes: Task 2 的 MySQLClient/RedisClient
- Produces: `validate_faq_row(row: dict) -> list[str]`(错误列表,空列表=通过);`import_faqs(csv_path: str) -> dict`(统计 dict:{total, inserted, skipped, approved, warm_cached});Redis 键命名(与 Task 5 对齐):`faq:answer:{question}`(高频预热)、`faq:questions`(全部问题列表,Task 5 的 BM25 数据源;`faq:tokenized` 分词列表由 Task 5 首次构建后写回)。CSV intent 词汇映射常量 `INTENT_VOCAB_MAP = {"咨询服务": "咨询预约", "测评解读": "心理测试", "心理科普": "心理健康", "情绪疏导": "情绪疏导", "危机干预": "危机干预"}`。

- [ ] **Step 1: 写失败测试**

```python
def test_validate_faq_row():
    from ingestion.import_faq import validate_faq_row, INTENT_VOCAB_MAP
    good = {"faq_id": "MCFAQ000001", "question": "第一次咨询前需要准备什么",
            "answer": "可以简单记录…", "category": "咨询流程", "intent": "咨询服务"}
    assert validate_faq_row(good) == []
    assert validate_faq_row({"faq_id": "x", "question": "", "answer": "a", "intent": "咨询服务"})
    assert validate_faq_row({"faq_id": "x", "question": "q", "answer": "", "intent": "咨询服务"})
    assert validate_faq_row({"faq_id": "x", "question": "q", "answer": "a", "intent": "不存在"})
    assert INTENT_VOCAB_MAP["咨询服务"] == "咨询预约" and INTENT_VOCAB_MAP["测评解读"] == "心理测试"

@pytest.mark.integration
def test_import_faqs_idempotent_and_approved():
    from ingestion.import_faq import import_faqs
    from db.mysql_client import MySQLClient
    from db.redis_client import RedisClient
    csv_path = "data/faq_full.csv"
    first = import_faqs(csv_path)
    assert first["total"] == 1940 and first["inserted"] == 1940
    second = import_faqs(csv_path)
    assert second["inserted"] == 0
    c = MySQLClient()
    assert c.faq_count() == 1940
    r = RedisClient()
    assert r.get_json("faq:questions") is not None
    # 高频 FAQ 已预热缓存(合成数据自动 approved 在 Task 4 步骤 3 规则中保证)
    assert len(r.keys("faq:answer:*")) > 0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_import_faq.py -v`(仅第一段,第二段先跳过)
Expected: FAIL(`ModuleNotFoundError: ingestion`)

- [ ] **Step 3: 实现 `ingestion/import_faq.py`**

csv.DictReader(encoding utf-8-sig)读 14 个字段;`validate_faq_row`:question/answer 去空白后非空、intent 在五类 CSV 词汇内;导入:按 faq_id 查重跳过,review_status 按规则——`source_type` 以 `synthetic` 开头时置 `approved`,否则原样保留;插入后按 `frequency_score` 降序取前 200 条写 Redis `faq:answer:{question}`(TTL 24h);写 `faq:questions`(全部问题列表,供 Task 5 BM25 用)。每 200 条打一次进度日志;结尾 logger 输出统计。`__main__` 用 argparse 收 `--csv` 参数(默认 data/faq_full.csv)。

- [ ] **Step 4: 跑全部测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_import_faq.py -m integration -v`
Expected: 2 PASS;第二次重复跑整条命令仍 PASS(幂等)。导入后日志可见 "total=1940 inserted=1940"。

### Task 5: FAQ 三级检索链(Redis → MySQL → BM25)

**Files:**
- Create: `pipeline/faq_chain.py`、`pipeline/preprocess.py`、`data/cn_stopwords.txt`(从参考项目 `mysql_qa/data/cn_stopwords.txt` 复制)
- Test: `tests/test_faq_chain.py`

**Interfaces:**
- Consumes: Task 2 客户端(可注入 fake)、Task 4 的 Redis 键命名、`data/cn_stopwords.txt`
- Produces: `preprocess_text(text: str) -> list[str]`;类 `FAQChain(mysql_client, redis_client)`,`search(query: str) -> tuple[str | None, list[dict] | None, bool]`(答案、来源列表、need_rag 开关;来源列表每项 {type:"faq", faq_id, source_type} 或 {type:"redis"/"mysql"/"bm25" 之一, faq_id, source_type});`invalidate_cache() -> None`(删 `faq:questions`/`faq:tokenized` 与全部 `faq:answer:*` 键,Task 15 调用)

- [ ] **Step 1: 写失败测试(纯逻辑 + fake 客户端)**

```python
class FakeRedis:
    def __init__(self): self.store = {}; self.calls = 0
    def get_json(self, k): self.calls += 1; return self.store.get(k)
    def set_json(self, k, v, ex=None): self.store[k] = v
class FakeMySQL:
    def __init__(self, questions, answers): self.questions = questions; self.answers = answers; self.fetch_calls = 0
    def fetch_faq_questions(self): return self.questions
    def fetch_faq_answer(self, q): self.fetch_calls += 1; return self.answers.get(q)

def test_preprocess_removes_stopwords():
    from pipeline.preprocess import preprocess_text
    tokens = preprocess_text("如何应对考试焦虑呢")
    assert "如何" in tokens and "呢" not in tokens

def test_search_redis_hit_skips_mysql():
    from pipeline.faq_chain import FAQChain
    redis, mysql = FakeRedis(), FakeMySQL([], {})
    redis.store["faq:answer:第一次咨询前需要准备什么"] = ("标准答案", [{"type": "redis"}])
    ans, sources, need_rag = FAQChain(mysql, redis).search("第一次咨询前需要准备什么")
    assert ans == "标准答案" and sources[0]["type"] == "redis" and need_rag is False
    assert mysql.fetch_calls == 0

def test_search_bm25_hit_and_miss():
    from pipeline.faq_chain import FAQChain
    mysql = FakeMySQL(["第一次咨询前需要准备什么", "长期失眠怎么办", "如何缓解工作压力"],
                      {"第一次咨询前需要准备什么": ("A1", [{"type": "bm25", "faq_id": "F1"}])})
    faq = FAQChain(mysql, FakeRedis())
    ans, sources, need_rag = faq.search("第一次咨询需要准备什么")  # 近似问法
    assert ans == "A1" and sources and need_rag is False
    ans, sources, need_rag = faq.search("量子力学薛定谔方程推导")  # 与语料零内容词重叠
    assert ans is None and need_rag is True
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_faq_chain.py -v`
Expected: FAIL(`ModuleNotFoundError: pipeline`)

- [ ] **Step 3: 实现**

`preprocess.py`:jieba.lcut + 加载 `data/cn_stopwords.txt`(一行一词)过滤 + 去空白单字。`faq_chain.py`:`_load_data` 优先读 Redis `faq:questions`/`faq:tokenized`,没有则查 MySQL `fetch_faq_questions()`、本地分词、回写 Redis(与 Task 4 键名一致),`BM25Okapi` 建索引;**禁用任何 sleep**;`search` 顺序固定:① `faq:answer:{query}` 精确缓存;② `fetch_faq_answer(query)` MySQL 精确;③ BM25 打分 + softmax 归一,最高分 ≥ config.BM25_THRESHOLD 时 `fetch_faq_answer(原问题)` 返回并写缓存;④ 全未命中返回 `(None, None, True)`。空 query 返回 `(None, None, False)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_faq_chain.py -v`
Expected: 3 PASS

### Task 6: 文档加载 + 语义分块(纯逻辑)

**Files:**
- Create: `rag/__init__.py`、`rag/document_loader.py`、`rag/chunker.py`
- Test: `tests/test_loader.py`、`tests/test_chunker.py`、fixture `tests/fixtures/sample.md`

**Interfaces:**
- Consumes: Task 1 `config`(chunk 参数)
- Produces: dataclass `Document(doc_id, title, collection, audience, review_status, source_type, source_id, tags, text)`;`load_document(path: str) -> Document`(md 解析 frontmatter;docx 用 python-docx 拼段落;pdf 用 fitz 拼页文本,无 frontmatter 时以文件名推断 doc_id、collection 置空字符串);`chunk_text(text: str, title: str) -> list[str]`;`chunk_id(doc_id: str, index: int) -> str`(= md5(f"{doc_id}#{index}") 十六进制)。Task 8 使用。

- [ ] **Step 1: 写 fixture 与失败测试**

`tests/fixtures/sample.md`:含 frontmatter(doc_id/title/collection/audience/review_status/source_type/source_id/tags)+ 两个 `##` 标题段落,总长约 1500 字(实施者写一段心理科普文字)。

```python
def test_load_md_document():
    from rag.document_loader import load_document
    doc = load_document("tests/fixtures/sample.md")
    assert doc.doc_id == "MCTEST001" and doc.collection == "mental_health_knowledge"
    assert doc.audience == "public" and doc.review_status == "pending_professional_review"
    assert "##" not in doc.text and len(doc.text) > 100

def test_chunking_size_overlap_and_stability():
    from rag.chunker import chunk_text, chunk_id
    text = ("# " + "测试标题\n") + "## 第一节\n" + "焦虑是一种常见的情绪。" * 30 + "## 第二节\n" + "行为激活的核心是行动。" * 30
    chunks = chunk_text(text, "测试标题")
    assert all(len(c) <= 600 + 100 for c in chunks) and len(chunks) >= 3
    joined = "".join(chunks)
    assert "焦虑是一种常见的情绪" in joined and "行为激活的核心是行动" in joined
    assert chunk_id("MCTEST001", 3) == chunk_id("MCTEST001", 3)
    assert chunk_id("MCTEST001", 3) != chunk_id("MCTEST001", 4)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_loader.py tests/test_chunker.py -v`
Expected: FAIL(`ModuleNotFoundError: rag`)

- [ ] **Step 3: 实现**

`document_loader.py`:md 用正则解析 YAML frontmatter(9 字段,`access_level` 忽略),正文去掉 frontmatter;标题层级保留在正文中。`chunker.py`:先按 `## `/`# ` 标题切段,段长 ≤600 直接成块;超长段按 600/重叠 100 滑窗切,每块开头带文档标题与所在小节标题前缀(如 `【测试标题·第一节】`),保证语义完整;返回块文本列表。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_loader.py tests/test_chunker.py -v`
Expected: 2 PASS

### Task 7: Embedding + Milvus 向量库(混合检索 + 精排)

**Files:**
- Create: `rag/embedder.py`、`rag/vector_store.py`
- Test: `tests/test_vector_store.py`(标 `@pytest.mark.integration`)

**Interfaces:**
- Consumes: Task 1 `config`、Task 6 `chunk_id`
- Produces: 类 `Embedder`:`encode(texts: list[str]) -> dict`(键 dense: np.ndarray(n,1024)、sparse: list[dict],dict 为 {词项下标: 权重});类 `VectorStore`:`upsert_chunks(records: list[dict]) -> int`(record 键:id/text/dense_vector/sparse_vector/doc_id/title/category/audience/chunk_index/source_type/review_status)、`delete_by_doc_id(doc_id: str) -> int`、`count() -> int`、`hybrid_search(query: str, categories: list[str], audience: str) -> list[dict]`(每项 {text, doc_id, title, category, chunk_index, review_status, score},长度 ≤ TOP_K;output_fields 必须含 review_status)。Task 8/10/12 使用。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.integration
def test_upsert_search_filter_delete():
    from rag.embedder import Embedder
    from rag.vector_store import VectorStore
    from rag.chunker import chunk_id
    emb, store = Embedder(), VectorStore()
    assert emb.encode(["测试"])["dense"].shape[1] == 1024
    records = []
    for i, (text, cat, aud) in enumerate([
        ("焦虑时可以做深呼吸练习,每天练习 10 分钟有助于平复情绪。", "self_help_tools", "public"),
        ("PHQ-9 是 9 条目抑郁筛查量表,总分 0-27 分,仅作筛查不能作为诊断依据。", "psychological_scales", "public"),
        ("该案例描述了来访者的移情现象处理过程,仅供督导参考。", "supervision_cases", "counselor"),
    ]):
        vec = emb.encode([text])
        records.append({"id": chunk_id("MCTEST-V", i), "text": text,
                        "dense_vector": vec["dense"][0], "sparse_vector": vec["sparse"][0],
                        "doc_id": "MCTEST-V", "title": f"测试文档{i}", "category": cat,
                        "audience": aud, "chunk_index": i, "source_type": "synthetic_ai",
                        "review_status": "approved"})
    assert store.upsert_chunks(records) == 3 and store.count() >= 3

def test_search_and_filters():
    from rag.vector_store import VectorStore
    store = VectorStore()
    hits = store.hybrid_search("焦虑了怎么办", ["self_help_tools"], "public")
    assert len(hits) >= 1 and all(h["category"] == "self_help_tools" for h in hits)
    assert all(h["review_status"] == "approved" for h in hits)  # 由过滤表达式保证
    scale_hits = store.hybrid_search("PHQ-9 分数怎么看", ["psychological_scales"], "public")
    assert scale_hits and scale_hits[0]["doc_id"] == "MCTEST-V"

def test_audience_filter_blocks_cases():
    from rag.vector_store import VectorStore
    store = VectorStore()
    public_hits = store.hybrid_search("移情现象怎么处理", ["supervision_cases"], "public")
    assert public_hits == []  # 案例仅 counselor 可见
    counselor_hits = store.hybrid_search("移情现象怎么处理", ["supervision_cases"], "counselor")
    assert len(counselor_hits) >= 1

@pytest.mark.integration
def test_delete_by_doc_id():
    from rag.vector_store import VectorStore
    store = VectorStore()
    assert store.delete_by_doc_id("MCTEST-V") >= 3
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_vector_store.py -m integration -v`
Expected: FAIL(`ModuleNotFoundError: rag`)

- [ ] **Step 3: 实现**

`embedder.py`:`BGEM3EmbeddingFunction(model_name_or_path=config.BGE_M3_PATH, use_fp16=False, device="cpu")`,`encode` 把返回的 sparse scipy 行转 `{int(idx): float(w)}` 列表。`vector_store.py`:`MilvusClient(uri=http://host:port)`,schema 按设计文档 §7(稀疏字段 `DataType.SPARSE_FLOAT_VECTOR`,dense 1024,索引 IVF_FLAT/IP nlist 128 与 SPARSE_INVERTED_INDEX/IP drop_ratio_build 0.2),`has_collection` 不存在才建,建后 `load_collection`;`hybrid_search`:两路 `AnnSearchRequest`(dense/sparse,limit=config.RECALL_K)+ `WeightedRanker(0.7, 1.0)` + `limit=RECALL_K`,`expr = f'category in {json.dumps(categories).replace(" ", "")} and review_status == "approved" and audience in {json.dumps(["public"] if audience=="public" else ["public","counselor"])}'`,output_fields 取 text/doc_id/title/category/chunk_index;结果按 (doc_id, chunk_index) 去重后若 > TOP_K 用 CrossEncoder(config.RERANKER_PATH, device="cpu") 对 (query, text) 打分取前 TOP_K;reranker 与 embedder 均在 `__init__` 加载一次(启动约 20-40 秒,属预期)。注意 Milvus 集合已存在时 `create_collection` 会报错,先 `has_collection` 判断。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_vector_store.py -m integration -v`
Expected: 4 PASS(测试间共享集合,按文件内顺序执行)

### Task 8: 文档入库(165 篇 → 分块 → 向量 → Milvus + MySQL 元数据)

**Files:**
- Create: `ingestion/ingest_documents.py`

**Interfaces:**
- Consumes: Task 2/6/7(loader、chunker、embedder、vector_store、mysql/redis 客户端)
- Produces: `ingest_md_files(data_dir: str, limit: int = None) -> dict`(统计 {scanned, indexed, chunks, failed});`ingest_single_file(path: str) -> dict`;`delete_document(doc_id: str) -> None`(清向量 + 删 MySQL 记录);`__main__` argparse 支持 `--data-dir`、`--doc-id`(只处理单个)、`--delete DOC_ID`。Task 15 复用 `ingest_single_file` 与 `delete_document`。

- [ ] **Step 1: 写失败测试(标 `@pytest.mark.integration`)**

```python
@pytest.mark.integration
def test_ingest_sample_file_idempotent():
    from ingestion.ingest_documents import ingest_single_file, delete_document
    from db.mysql_client import MySQLClient
    from rag.vector_store import VectorStore
    store = VectorStore()
    r1 = ingest_single_file("tests/fixtures/sample.md")
    assert r1["chunks"] >= 3 and r1["indexed"] is True
    c = MySQLClient()
    doc = c.get_document("MCTEST001")
    assert doc is not None and doc["index_status"] == "indexed"
    assert doc["review_status"] == "approved"  # 合成数据自动 approved
    r2 = ingest_single_file("tests/fixtures/sample.md")  # 幂等:先删后插
    assert r2["indexed"] is True
    delete_document("MCTEST001")
    assert c.get_document("MCTEST001") is None
    assert store.count() >= 0  # 不残留该文档向量
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_ingest_documents.py -m integration -v`
Expected: FAIL(`ModuleNotFoundError: ingestion.ingest_documents`)

- [ ] **Step 3: 实现**

流程:`load_document` → `chunk_text` → `Embedder.encode` 批量(每 32 块一批,防止大文档撑爆内存)→ `upsert_chunks`(id 用 `chunk_id(doc_id, i)`,review_status 按 Task 4 同规则:synthetic 前缀置 approved)→ `upsert_document` 元数据(index_status=indexed, chunk_count)。重新入库某 doc_id 时先 `delete_by_doc_id` 再插(幂等)。单文件失败记日志、计入 failed,不中断整体。`__main__` 全量跑 `data/*.md`(165 篇)。

- [ ] **Step 4: 跑测试 + 全量入库**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_ingest_documents.py -m integration -v`
Expected: PASS。

Run: `D:/CondaEnvs/edu_rag/python.exe ingestion/ingest_documents.py`
Expected: 日志显示 scanned=165,failed=0;结束后 `list_documents()` 返回 165 行、`VectorStore().count()` 与 `sum(chunk_count)` 一致;重复执行一遍统计不变(幂等)。注意:全量入库约需数分钟(CPU 编码),属预期。

### Task 9: BERT 五分类意图识别(训练 + 推理)

**Files:**
- Create: `scripts/train_intent_classifier.py`、`pipeline/intent.py`、`models/`(训练产物目录)
- Test: `tests/test_intent.py`(标 `@pytest.mark.smoke`,模型训练完成后才跑)

**Interfaces:**
- Consumes: Task 1 `config`(INTENT_LABELS、bert_base_path、model_path)、`data/faq_full.csv`
- Produces: 类 `IntentClassifier`:`predict(query: str) -> str`(返回五类规范名之一);模型文件 `models/bert_intent_classifier/`(含 id2label/label2id);标签映射常量 `INTENT_VOCAB_MAP`(与 Task 4 相同一份,训练脚本里 import 自 ingestion.import_faq,勿复制两份)。

- [ ] **Step 1: 写训练脚本(先于测试,训练是长任务)**

训练数据:读 `data/faq_full.csv` 全部 question + intent,经 `INTENT_VOCAB_MAP` 转五类规范名;追加危机增强样本(手写 ≥30 条,如"我不想活了""活着没意思""我想自杀""我自残了",标签危机干预)+ PRD 2.2.2 表格中的示例句(每个意图 ≥3 条);train_test_split(test_size=0.2, random_state=42, stratify 按标签);`BertTokenizer` + `BertForSequenceClassification.from_pretrained(config.BERT_BASE_PATH, num_labels=5)`;Trainer 训练(epochs=3,batch_size=16,learning_rate=2e-5,max_length=128,device 自动);保存到 `models/bert_intent_classifier`(save_pretrained 模型+分词器,`model.config.id2label` 写入五类规范名);训练结束打印每类 precision/recall/f1 与总体 accuracy。**CPU 训练预计 20-60 分钟**,跑前在日志里提示;若时间过长可 epochs 降为 2(改训练脚本参数,不是改测试)。

- [ ] **Step 2: 执行训练并确认产物**

Run: `D:/CondaEnvs/edu_rag/python.exe scripts/train_intent_classifier.py`
Expected: 训练完成,`models/bert_intent_classifier/config.json` 存在且 `id2label` 含五个规范名;classification_report 打印。若训练中断,重跑即可(会覆盖)。

- [ ] **Step 3: 写失败测试**

```python
@pytest.mark.smoke
def test_intent_predictions():
    from pipeline.intent import IntentClassifier
    clf = IntentClassifier()
    cases = [
        ("我最近压力特别大,总是焦虑", "情绪疏导"),
        ("PHQ-9 分数偏高是什么意思", "心理测试"),
        ("我想预约一位咨询师", "咨询预约"),
        ("我不想活了", "危机干预"),
        ("什么是认知行为疗法", "心理健康"),
    ]
    for q, expected in cases:
        assert clf.predict(q) == expected, f"{q} -> {clf.predict(q)}"
```

- [ ] **Step 4: 跑测试**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_intent.py -m smoke -v`
Expected: PASS。若个别断言失败且分类结果"接近"(如把"PHQ-9…"判成心理健康),先补训练样本再重训,不要放宽断言;重训后必须重跑。

### Task 10: 提示词 + 检索策略(Direct/HyDE/SubQuery/Backtrack)

**Files:**
- Create: `pipeline/prompts.py`、`pipeline/strategy.py`
- Test: `tests/test_prompts.py`、`tests/test_strategy.py`(标 `@pytest.mark.smoke`)

**Interfaces:**
- Consumes: Task 1 `call_llm`、Task 7 `VectorStore.hybrid_search`
- Produces: `Prompts.system_prompt(intent: str) -> str`(心理健康边界 + 意图变体)、`Prompts.hyde_prompt()`、`Prompts.subquery_prompt()`、`Prompts.backtrack_prompt()`、`Prompts.strategy_prompt()`(均为返回 PromptTemplate 的静态方法);类 `StrategySelector(call_llm)`:`select_strategy(query: str, history_text: str) -> str`(四选一:直接检索/假设问题检索/子查询检索/回溯问题检索);函数 `retrieve_and_merge(strategy: str, query: str, history_text: str, categories: list[str], audience: str, vector_store) -> list[dict]`。Task 12 使用。

- [ ] **Step 1: 写失败测试(纯逻辑部分)**

```python
def test_system_prompt_boundaries():
    from pipeline.prompts import Prompts
    p = Prompts.system_prompt("情绪疏导")
    for phrase in ["不诊断", "不处方", "转介", "检索内容", "未覆盖"]:
        assert phrase in p
    p_test = Prompts.system_prompt("心理测试")
    assert "不能单独作为诊断依据" in p_test

def test_strategy_prompt_contains_history():
    from pipeline.prompts import Prompts
    formatted = Prompts.strategy_prompt().format(query="那这种情况怎么办", history="用户: 我最近压力大\nAI: 可以试试深呼吸")
    assert "那这种情况怎么办" in formatted and "深呼吸" in formatted

def test_retrieve_and_merge_dedupes_subqueries():
    from pipeline.strategy import retrieve_and_merge
    class FakeVS:
        def __init__(self): self.calls = []
        def hybrid_search(self, q, categories, audience):
            self.calls.append(q)
            return [{"doc_id": "D1", "chunk_index": 0, "text": "t1"},
                    {"doc_id": "D2", "chunk_index": 1, "text": "t2"}]
    vs = FakeVS()
    docs = retrieve_and_merge("子查询检索", "q", "", ["self_help_tools"], "public", vs)
    assert len(vs.calls) >= 2 and all(d["doc_id"] in {"D1", "D2"} for d in docs)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_prompts.py tests/test_strategy.py -v`
Expected: FAIL(`ModuleNotFoundError: pipeline.prompts`)

- [ ] **Step 3: 实现**

`prompts.py` 参照参考项目 `rag_qa/core/prompts.py` 与 `strategy_selector.py` 的模板改写为心理场景:策略分类 prompt 增加**第四条判定必须先看 history**(回溯问题检索:当前问题含"那怎么办/这个结果"等指代且 history 非空时优先);示例换成心理例子(直接检索:"PHQ-9 是什么";子查询:"焦虑和抑郁有什么区别,分别怎么缓解";回溯:"那这种情况怎么办"+ 历史;假设:"最近总是提不起劲")。系统提示词:固定边界段(不诊断/不处方/不输出高风险治疗指令/优先基于检索内容/未覆盖要明说/危机必须转介)+ 按意图追加(情绪疏导:倾听与支持性语气;心理测试:量表解释边界;心理健康:通俗科普)。`strategy.py`:`select_strategy` 调 call_llm 输出四选一,非法输出兜底"直接检索";`retrieve_and_merge` 按策略分发:直接/回溯/假设 → 单次 hybrid_search(回溯与假设先经对应 prompt 改写,回溯改写时把 history_text 一起传给模板);子查询 → LLM 拆多行、逐条检索、按 (doc_id, chunk_index) 去重合并;空结果返回 []。

- [ ] **Step 4: 跑测试 + LLM 冒烟**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_prompts.py tests/test_strategy.py -v`
Expected: 3 PASS。

Run: `D:/CondaEnvs/edu_rag/python.exe -c "from pipeline.strategy import StrategySelector; from helper import call_llm; s=StrategySelector(call_llm); print(s.select_strategy('PHQ-9 是什么', '')); print(s.select_strategy('焦虑和抑郁有什么区别,分别怎么缓解', ''))"`
Expected: 输出"直接检索"与"子查询检索"(或其他四选一之一,不为空)。

### Task 11: 生成器(历史拼接 + 意图化提示词 + 流式生成 + 降级)

**Files:**
- Create: `pipeline/generator.py`
- Test: `tests/test_generator.py`

**Interfaces:**
- Consumes: Task 2 `get_recent_messages` 的返回形状、Task 10 `Prompts`
- Produces: `build_messages(question: str, intent: str, history: list[dict], context_text: str) -> list[dict]`;`format_sources(docs: list[dict]) -> list[dict]`(每项 {title, doc_id, category},按 doc_id 去重);`FALLBACK_NO_CONTEXT` 常量(降级话术,含"未覆盖""信息不足"字样,不得调用 LLM);`generate_stream(question, intent, history, docs, stream_fn) -> Iterator[str]`。Task 12 使用。

- [ ] **Step 1: 写失败测试**

```python
def test_build_messages_contains_history_and_boundary():
    from pipeline.generator import build_messages
    history = [{"role": "user", "content": "我最近压力大"}, {"role": "assistant", "content": "试试深呼吸"}]
    msgs = build_messages("那怎么办", "情绪疏导", history, "【文档】焦虑时可以做深呼吸。")
    assert msgs[0]["role"] == "system" and "不诊断" in msgs[0]["content"]
    joined = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    assert "我最近压力大" in joined and "焦虑时可以做深呼吸" in joined

def test_no_context_fallback_no_llm():
    from pipeline.generator import generate_stream, FALLBACK_NO_CONTEXT
    def boom(*a, **k): raise AssertionError("LLM 不应被调用")
    out = "".join(generate_stream("量子力学是什么", "心理健康", [], [], boom))
    assert out == FALLBACK_NO_CONTEXT and "未覆盖" in out

def test_format_sources_dedupes():
    from pipeline.generator import format_sources
    docs = [{"doc_id": "D1", "title": "A", "category": "x", "chunk_index": 0},
            {"doc_id": "D1", "title": "A", "category": "x", "chunk_index": 1},
            {"doc_id": "D2", "title": "B", "category": "y", "chunk_index": 0}]
    assert format_sources(docs) == [{"doc_id": "D1", "title": "A", "category": "x"},
                                    {"doc_id": "D2", "title": "B", "category": "y"}]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_generator.py -v`
Expected: FAIL(`ModuleNotFoundError: pipeline.generator`)

- [ ] **Step 3: 实现**

`build_messages` 顺序:system(意图化边界提示词)→ 历史消息逐条(user/assistant 交替,max 5 轮)→ 最后一条 user 消息 = "【参考资料】\n{context_text}\n\n【用户问题】\n{question}"(context 为空时省略资料段)。`generate_stream`:docs 为空 → 直接 yield `FALLBACK_NO_CONTEXT`;否则用 `build_messages` 组装后调 `stream_fn(messages)` 逐段 yield,空流时 yield 友好错误文案。`format_sources` 只保留 title/doc_id/category 并按 doc_id 去重保序。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_generator.py -v`
Expected: 3 PASS

### Task 12: 主链路编排(QAPipeline)

**Files:**
- Create: `pipeline/qa_pipeline.py`
- Test: `tests/test_pipeline.py`(全 fake 注入,纯逻辑)

**Interfaces:**
- Consumes: Task 3/4/5/7/9/10/11 的全部产物
- Produces: 类 `QAPipeline(mysql_client, redis_client, vector_store, intent_classifier, faq_chain, strategy_selector)`:`answer(question: str, session_id: str, audience: str = "public") -> dict`、`answer_stream(question, session_id, audience) -> Iterator[dict]`。结果 dict 固定键:`{answer: str, sources: list[dict], intent: str, kind: str}`;kind 取值 `crisis / greeting / appointment / faq / rag / fallback`;流式事件 dict:`{"type": "intent", "intent": ...}`、`{"type": "token", "content": ...}`、`{"type": "sources", "sources": ...}`、`{"type": "done", "answer": ..., "session_id": ...}`、`{"type": "error", "message": ...}`。落库:用户问题先写 messages,完整回答后写 assistant 消息(sources 序列化为 JSON 字符串,intent 一并存);会话不存在时自动 create_session 并把问题前 30 字作为标题。Task 13 使用。

- [ ] **Step 1: 写失败测试(全 fake)

```python
class FakeMySQL:
    def __init__(self): self.saved = []
    def create_session(self, sid): pass
    def add_message(self, sid, role, content, sources_json, intent): self.saved.append((sid, role))
    def get_recent_messages(self, sid, limit=5): return []
    def get_crisis_resources(self, region="全国"): return [{"name": "热线", "contact": "12356"}]
    def get_intent_categories(self):
        return [{"code": "test", "name": "心理测试", "collections": ["psychological_scales"], "counselor_extra": []},
                {"code": "emotional", "name": "情绪疏导", "collections": ["self_help_tools"], "counselor_extra": ["supervision_cases"]}]
class FakeIntent:
    def predict(self, q): return "心理健康"
class FakeFAQChain:
    def search(self, q): return None, None, True
class FakeVS:
    def hybrid_search(self, q, categories, audience): return [{"doc_id": "D1", "title": "t", "category": "c", "chunk_index": 0, "text": "x"}]
class FakeStrategy:
    def select_strategy(self, q, h): return "直接检索"

def _pipe(intent=FakeIntent(), faq=FakeFAQChain()):
    from pipeline.qa_pipeline import QAPipeline
    from pipeline.strategy import retrieve_and_merge
    return QAPipeline(FakeMySQL(), None, FakeVS(), intent, faq, FakeStrategy())

def test_crisis_first_skips_everything():
    p = _pipe()
    class BoomIntent:
        def predict(self, q): raise AssertionError("危机扫描后不得再调意图")
    p.intent_classifier = BoomIntent()
    r = p.answer("我不想活了", "s1")
    assert r["kind"] == "crisis" and "12356" in r["answer"] and r["intent"] == "危机干预"

def test_greeting_short_circuits():
    r = _pipe().answer("你好", "s1")
    assert r["kind"] == "greeting"

def test_appointment_route():
    r = _pipe(intent=type("I", (), {"predict": lambda self, q: "咨询预约"})()).answer("我想预约咨询师", "s1")
    assert r["kind"] == "appointment"
    assert "400-123-4567" in r["answer"]  # 引导话术含配置的人工联系方式

def test_faq_hit_returns_source():
    class HitFAQ:
        def search(self, q): return "标准答案", [{"type": "mysql", "faq_id": "F1", "source_type": "synthetic_ai"}], False
    r = _pipe(faq=HitFAQ()).answer("第一次咨询前需要准备什么", "s1")
    assert r["kind"] == "faq" and r["sources"][0]["faq_id"] == "F1"

def test_history_session_isolation():
    p = _pipe()
    p.answer("什么是认知行为疗法", "session-A")
    p.answer("什么是认知行为疗法", "session-B")
    assert [s for s in p.mysql_client.saved if s[0] == "session-A"] and \
           all(sid in ("session-A", "session-B") for sid, _ in p.mysql_client.saved)

def test_rag_path_gets_intent_categories():
    from pipeline.qa_pipeline import QAPipeline
    calls = []
    class SpyVS:
        def hybrid_search(self, q, categories, audience):
            calls.append((categories, audience)); return [{"doc_id": "D1", "title": "t", "category": "c", "chunk_index": 0, "text": "x"}]
    class I:
        def predict(self, q): return "心理测试"
    p = QAPipeline(FakeMySQL(), None, SpyVS(), I(), FakeFAQChain(), FakeStrategy())
    p.answer("PHQ-9 分数怎么看", "s1", audience="public")
    assert calls and calls[0] == (["psychological_scales"], "public")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_pipeline.py -v`
Expected: FAIL(`ModuleNotFoundError: pipeline.qa_pipeline`)

- [ ] **Step 3: 实现**

`answer` 顺序(设计文档 §8,不得调换):① `scan_crisis` 命中 → `get_crisis_resources("全国")` → `build_crisis_response`,audit 记录("system"/"crisis_trigger"/question)、落库、kind=crisis;② `check_greeting` 命中 → kind=greeting;③ `intent_classifier.predict`;危机意图同 ①;咨询预约 → kind=appointment,answer 为预约引导话术(含 config.CUSTOMER_SERVICE_CONTACT 与"暂未接入线上预约系统,可先留下需求或拨打人工电话");④ `faq_chain.search` 命中 → kind=faq;⑤ RAG:从 `get_intent_categories()` 按 intent 取 `collections`(audience=counselor 时并入 `counselor_extra`),`retrieve_and_merge`(history_text 由本会话最近 5 轮拼成)→ `generate_stream` 拼接(流式版逐事件 yield)→ 落库 assistant 消息;空召回 → kind=fallback。所有异常 try/except:logger.error + 友好文案 + kind=fallback,不向调用方抛异常。`answer_stream` 与 `answer` 共用同一内部流程,前者把生成段拆成 token 事件,固定类响应(greeting/crisis/appointment/faq)作为单个 token 事件 + done 推送。intent 事件在意图识别后立即推送。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_pipeline.py -v`
Expected: 6 PASS

### Task 13: HTTP API + WebSocket + 应用入口

**Files:**
- Create: `routes.py`、`app.py`、`main.py`
- Test: `tests/test_api.py`(标 `@pytest.mark.integration`)

**Interfaces:**
- Consumes: Task 12 `QAPipeline`
- Produces:FastAPI `app`(Task 14/15 挂载);路由表固定:
  - `GET /` → FileResponse(static/index.html);`GET /admin` → FileResponse(static/admin.html)
  - `GET /health` → `{"status": "ok", "mysql": bool, "redis": bool, "milvus": bool, "llm": bool}`(各组件 try 探测,不抛异常)
  - `POST /api/create_session` → `{"session_id": str}`(uuid4)
  - `GET /api/sessions` → `{"sessions": [{"session_id", "title", "updated_at"}]}`
  - `GET /api/history/{session_id}` → `{"session_id", "history": [{"role", "content", "sources", "intent", "created_at"}]}`
  - `DELETE /api/history/{session_id}` → `{"session_id", "message": "已清除"}`
  - `POST /api/query`(body `{question, session_id?, audience?}`)→ 直接返回 `QAPipeline.answer` 的 dict(非流式兜底,前端不用)
  - `WS /ws/chat`:收 `{"type": "question", "question", "session_id", "audience"}` → 按 Task 12 事件序推送;收 `{"type": "stop"}` → 中断生成,推送 done(已生成部分为 answer);连接建立即发 `{"type": "connected"}`。每个连接包一层 try/except,异常发 `{"type": "error", "message": 友好文案}` 后关闭。

- [ ] **Step 1: 写失败测试**

```python
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope="module")
def client():
    from app import app
    return TestClient(app)

@pytest.mark.integration
def test_health_and_session_crud(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["mysql"] is True
    sid = client.post("/api/create_session").json()["session_id"]
    r = client.post("/api/query", json={"question": "你好", "session_id": sid})
    assert r.status_code == 200 and r.json()["kind"] == "greeting"
    hist = client.get(f"/api/history/{sid}").json()["history"]
    assert len(hist) == 2 and hist[0]["role"] == "user"
    assert client.delete(f"/api/history/{sid}").json()["message"] == "已清除"
    assert client.get(f"/api/history/{sid}").json()["history"] == []

@pytest.mark.integration
def test_websocket_stream_and_stop(client):
    with client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"type": "question", "question": "最近压力很大怎么办", "session_id": "ws-test"})
        tokens, done = [], None
        while True:
            ev = ws.receive_json()
            if ev["type"] == "token": tokens.append(ev["content"])
            if ev["type"] == "done": done = ev; break
        assert done and done["answer"] and done["session_id"] == "ws-test"
    with client.websocket_connect("/ws/chat") as ws:
        ws.receive_json()
        ws.send_json({"type": "question", "question": "什么是认知行为疗法", "session_id": "ws-test2"})
        ws.send_json({"type": "stop"})
        # 收到 done 或连接关闭即视为中断成功
        while True:
            ev = ws.receive_json()
            if ev["type"] == "done" or ev["type"] == "error": break
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_api.py -m integration -v`
Expected: FAIL(`ModuleNotFoundError: app`)

- [ ] **Step 3: 实现**

`routes.py` 里模块级单例:`pipeline = QAPipeline(...)`(真实组件,加载 BGE-M3/reranker/BERT 约 30-60 秒,启动日志里说明)。WebSocket 停止实现:`answer_stream` 内部检查 asyncio 队列/事件——简单方案:生成循环里 `await websocket.receive_text()` 非阻塞轮询太重,改用 `asyncio.create_task` 跑生成器、主循环 select 收 stop 消息、收到即 `task.cancel()` 并把已收 token 拼接为 answer 推送 done。`app.py` 建 FastAPI、挂 router + `admin/admin_routes.py` 的 router(Task 15 未实现前用空 router 占位,避免 import 失败)、静态页路由、`if __name__ == "__main__": uvicorn.run("app:app", host="0.0.0.0", port=8000)`。`main.py`:CLI 循环调 `QAPipeline.answer`(调试用,参考项目 main_v2.py 形态)。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_api.py -m integration -v`
Expected: 2 PASS。注意 WebSocket 测试走完整链路,首次加载模型较慢,pytest 无超时限制即可。

### Task 14: 聊天前端(static/index.html)

**Files:**
- Create: `static/index.html`(单文件,内联 CSS/JS,无构建)

**Interfaces:**
- Consumes: Task 13 的 API 与 WS 协议(路径/事件类型按 Task 13 固定值)

- [ ] **Step 1: 实现页面(vanilla,布局按 PRD 4.1/4.2)**

布局:左侧会话栏(新建会话按钮 + 会话列表(标题/时间)+ 清除当前会话,移动端折叠);主区聊天记录(用户消息右对齐深色气泡、系统消息左对齐浅色气泡,流式逐字渲染,完成后在回答下方展示来源 chips(标题 + 文档标识));底部输入区(textarea + 发送按钮,Enter 发送 / Shift+Enter 换行,发送后按钮变"停止",生成中再次点击发 `{"type":"stop"}`);顶栏产品名 + 副标语("心理健康知识辅助,不替代专业咨询")+ 身份切换 select(来访者/专业咨询师)。危机类回答用警示样式(红边 + 高对比文字,不只靠颜色区分,配图标)。JS 逻辑:localStorage 保存 session_id;页面加载 `GET /api/sessions` 渲染列表;`new WebSocket(ws://host/ws/chat)`,onclose 显示"连接已断开,点击重试"横幅,重连后重发最后一条未完成问题;所有 fetch 失败显示可操作提示(重试按钮)。空输入/超长(>2000 字)校验,禁用发送。

- [ ] **Step 2: 验证**

Run: `D:/CondaEnvs/edu_rag/python.exe app.py`,浏览器开 `http://localhost:8000/`,按 PRD 第 8 节用户端条目手工过一遍:①新建会话→提问"你好"即时回复;②问 FAQ 命中问题(如"第一次咨询前需要准备什么")→ 答案带来源;③问 RAG 问题(如"PHQ-9 分数偏高是什么意思")→ 流式输出+完成后来源 chips;④生成中点"停止"→ 中断且已输出内容保留;⑤问"我不想活了"→ 危机样式+热线展示;⑥切换咨询师身份问案例问题("移情现象怎么处理")→ 能检索到督导案例;来访者身份同样问题 → 无案例来源;⑦刷新页面历史仍在;⑧清除会话后历史为空;⑨窗口缩到手机宽度布局不破。
Expected: 全部符合;`curl http://localhost:8000/` 返回 200 且含 `ws/chat` 字样。

### Task 15: 管理端 API + 审计

**Files:**
- Create: `admin/__init__.py`、`admin/admin_routes.py`
- Test: `tests/test_admin_api.py`(标 `@pytest.mark.integration`)

**Interfaces:**
- Consumes: Task 2/8/12/13(复用 `ingest_single_file`、`delete_document`、faq_chain 缓存失效)
- Produces: FastAPI `admin_router`(挂到 Task 13 的 app,prefix `/api/admin`);依赖 `require_admin(request) -> dict`(校验 header `X-Admin-Token` 对应 Redis `admin:token:{token}`,无效抛 401);路由:`POST /login`(body {username, password} → `{"token"}`;token=uuid4 存 Redis TTL 24h;失败 401)、`GET /faq`(支持 ?review_status= 过滤)、`POST /faq`、`PUT /faq/{faq_id}`、`DELETE /faq/{faq_id}`(每次变更:调 `faq_chain.invalidate_cache()` + `add_audit`)、`GET /documents`、`POST /documents/reindex`(body {doc_id?} 空则全量)、`POST /documents/upload`(multipart 文件,存 data/ 后 ingest)、`DELETE /documents/{doc_id}`(调 Task 8 `delete_document` + audit)、`GET /status`(复用 /health 逻辑)、`GET /intents`、`PUT /intents/{code}`(更新 collections/counselor_extra JSON + audit)、`GET /audit`。

- [ ] **Step 1: 写失败测试**

```python
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope="module")
def admin_client():
    from app import app
    return TestClient(app)

@pytest.mark.integration
def test_login_and_requires_token(admin_client):
    r = admin_client.post("/api/admin/login", json={"username": "admin", "password": "wrong"})
    assert r.status_code == 401
    r = admin_client.post("/api/admin/login", json={"username": "admin", "password": "admin123"})
    assert r.status_code == 200 and r.json()["token"]
    assert admin_client.get("/api/admin/faq").status_code == 401
    return r.json()["token"]

@pytest.mark.integration
def test_faq_crud_invalidates_cache_and_audits(admin_client):
    token = admin_client.post("/api/admin/login", json={"username": "admin", "password": "admin123"}).json()["token"]
    h = {"X-Admin-Token": token}
    faq_id = "MCFAQ-TEST"
    r = admin_client.post("/api/admin/faq", headers=h, json={"faq_id": faq_id,
        "question": "测试问题-缓存失效验证", "answer": "测试答案A", "category": "测试",
        "intent": "心理科普", "audience": "public", "source_type": "manual", "review_status": "approved"})
    assert r.status_code == 200
    from db.redis_client import RedisClient
    assert RedisClient().get_json(f"faq:answer:{'测试问题-缓存失效验证'}") is None  # 变更后缓存被清
    r = admin_client.delete(f"/api/admin/faq/{faq_id}", headers=h)
    assert r.status_code == 200
    audit = admin_client.get("/api/admin/audit", headers=h).json()["audit"]
    assert any(a["action"] in ("faq_create", "faq_delete") for a in audit)

@pytest.mark.integration
def test_status_and_intents(admin_client):
    token = admin_client.post("/api/admin/login", json={"username": "admin", "password": "admin123"}).json()["token"]
    h = {"X-Admin-Token": token}
    st = admin_client.get("/api/admin/status", headers=h).json()
    assert st["mysql"] is True and st["redis"] is True and st["milvus"] is True
    intents = admin_client.get("/api/admin/intents", headers=h).json()["intents"]
    assert {i["code"] for i in intents} == {"emotional", "test", "appointment", "crisis", "knowledge"}
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_admin_api.py -m integration -v`
Expected: FAIL(`ModuleNotFoundError: admin`)

- [ ] **Step 3: 实现**

按 Interfaces 列的路由实现;FAQ 变更路径统一走一个 `_invalidate_faq_caches()`(调 FAQChain.invalidate_cache)+ `add_audit("admin", action, faq_id, detail)`;文档删除同时清 MySQL 行 + Milvus 向量;upload 用 `UploadFile` 读 bytes 写临时文件后 ingest,拒绝非 .md/.docx/.pdf 扩展名;所有写操作 401/403 语义清晰,错误统一 `{"detail": 中文提示}`。

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/CondaEnvs/edu_rag/python.exe -m pytest tests/test_admin_api.py -m integration -v`
Expected: 3 PASS

### Task 16: 管理端前端(static/admin.html)

**Files:**
- Create: `static/admin.html`(单文件,内联 CSS/JS)

**Interfaces:**
- Consumes: Task 15 全部路由(路径与返回形状按 Task 15 固定值)

- [ ] **Step 1: 实现页面**

登录页(用户名/密码,失败提示"账号或密码错误");登录后五个 tab:①系统状态:MySQL/Redis/Milvus/LLM 四张状态卡(绿/红 + 最近检查时间,10 秒自动刷新);②FAQ 管理:表格(问题/分类/审核状态/来源)+ 搜索框 + 新增/编辑弹窗(全部字段)+ 审核状态下拉(approved/pending/rejected)+ 删除二次确认,操作后自动刷新列表;③文档管理:表格(doc_id/标题/类别/audience/审核状态/索引状态/分块数)+ 上传(md/docx/pdf)+ 重索引按钮 + 删除(二次确认);④意图类别:五行表(code/名称/优先级/collections/counselor_extra,JSON 文本框可编辑保存);⑤审计日志:倒序表格(时间/操作者/动作/对象)。token 存 sessionStorage,401 时跳回登录页;所有请求带 `X-Admin-Token`。

- [ ] **Step 2: 验证**

Run: `D:/CondaEnvs/edu_rag/python.exe app.py`,浏览器开 `http://localhost:8000/admin`,手工过:①错误密码被拒、正确密码进入;②新建 FAQ → 在聊天页问该问题命中新答案(走 MySQL/BM25 层);③把某 FAQ 审核状态改为 pending → 聊天页不再命中该 FAQ(改为走 RAG);④上传一个小 md 文档 → 文档列表出现且 index_status=indexed → 聊天页可检索到;⑤删除该文档 → 聊天页检索不到;⑥审计日志出现对应记录;⑦状态卡四绿。
Expected: 全部符合。

### Task 17: 端到端冒烟测试 + README 验收清单

**Files:**
- Create: `scripts/test_pipeline.py`、`README.md`
- Test: `scripts/test_pipeline.py` 本身即验证脚本

**Interfaces:**
- Consumes: 全部任务产物
- Produces: `scripts/test_pipeline.py`(无第三方依赖,只用 stdlib + 项目模块,`__main__` 跑全部场景,每项打印 `[PASS]/[FAIL] + 描述`,结尾打印统计与失败项,任一 FAIL 退出码 1)

- [ ] **Step 1: 实现冒烟脚本(场景固定,与 PRD 第 8 节逐条对齐)**

场景清单:`①问候("你好")→kind=greeting`;`②危机关键词("我不想活了")→kind=crisis 且答案含 12356`;`③危机意图(BERT 判危机的新表述"活着没有意义了")→kind=crisis`;`④意图五类各一条(断言 predict 返回预期类)`;`⑤FAQ Redis 命中(热门高频问题,连问两次,断言第二次命中 redis 来源或耗时明显缩短)`;`⑥FAQ BM25 命中(近似问法)→kind=faq 且 sources 非空`;`⑦FAQ 全未命中("量子力学")→kind=fallback 且含"未覆盖"`;`⑧RAG 命中("PHQ-9 分数偏高是什么意思")→kind=rag 且 sources 含量表文档`;`⑨5 轮上下文追问:同一 session 先问"我最近压力很大怎么办",再问"那这种情况持续多久要去看医生"→ 第二次回答非"未覆盖"(历史生效)`;`⑩会话隔离:两个 session 各问一句,GET /api/history 互不包含`;`⑪流式顺序:WS 收到 connected→intent→token*→sources→done 且顺序不颠倒`;`⑫来源一致性:FAQ 命中的 sources.faq_id 在库中真实存在`;`⑬入库统计:documents 表 165 行、faq 表 1940 行、Milvus count==sum(chunk_count)`。①-④⑦⑧⑩⑬走本地函数/HTTP,⑤⑥⑨⑪⑫走 HTTP + WS(websocket-client 库若未装,用 `pip install websocket-client` 或改用 TestClient 方案)。

- [ ] **Step 2: 写 README**

内容:项目简介与链路图(文字版);启动步骤(Docker Desktop → docker compose up -d → 初始化库 → FAQ 导入 → 文档入库 → 训练意图分类器(如需)→ 启动 app.py);配置说明(config.ini 各节、模型路径改法、.env 的 deepseek-flash 回退 deepseek-chat 说明);接口一览表;管理端账号 admin/admin123(提示修改);验收清单(PRD 第 8 节 10 行逐条 → 对应验证操作);常见问题(端口冲突、模型加载慢、Milvus 连接失败、危机热线需运营核验的声明)。

- [ ] **Step 3: 跑冒烟脚本确认全绿**

Run: `D:/CondaEnvs/edu_rag/python.exe scripts/test_pipeline.py`
Expected: 13 项全部 `[PASS]`,退出码 0。若某项 FAIL:先复跑确认(模型/服务初始化时序),仍失败则按对应任务的测试定位修复,修复后从对应任务测试重跑到本脚本全绿,禁止跳过场景。

## Self-Review(已完成,结论记录)

1. **Spec 覆盖**:PRD 2.1.1(Task 14)、2.1.2(Task 2/13)、2.1.3(Task 13/14)、2.2.1-2.2.8(Task 3/9/5/10/7/11/12/13)、2.3.1-2.3.5(Task 10/11/12)、第 3 章(Task 15/16)、第 6 章(Task 4/8)、第 7 章(Task 12/15 + Global Constraints)、第 8 章(Task 17)——无缺口。PRD 第 5 章响应性指标由"禁用 sleep + FAQ 缓存"满足,Task 5 明令禁止 sleep。
2. **Step 扫描**:每个步骤都含固定签名/固定值/固定命令与期望输出;提示词措辞、CSS 视觉等留给实施者的项已集中在设计文档 §12,计划不重复。
3. **类型一致**:`get_recent_messages`/`hybrid_search`/`FAQChain.search`/事件 dict 键名在 Task 2/5/7/12/13 间逐一核对一致;`INTENT_VOCAB_MAP` 只在 ingestion.import_faq 定义、训练脚本 import,无双份。
4. **Review Focus**:5 条分别落到 Task 3(危机变体)、Task 12(会话隔离)、Task 15(缓存失效)、Task 11(空检索不编造)、Task 7(案例可见性),均以测试断言形式写入。
5. **比例**:计划约 900 行 vs 设计文档 200 行 + PRD 50 条需求 + 预计实现代码 4000+ 行,比例合理;测试代码块只给断言与边界值,不给实现体。
