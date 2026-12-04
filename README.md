# MindCare 心语 · 智能心理咨询问答系统

基于 RAG 的智能心理咨询问答系统(依据 [PRD](docs/MindCare_心语_智能心理咨询问答系统_产品需求文档_PRD.md) 与 [设计文档](docs/superpowers/specs/2026-12-04-mindcare-design.md) 实施)。

## 问答链路

```
用户提问 → 危机关键词扫描(最高优先级)→ 问候规则 → BERT 五分类意图识别
        → 危机/预约分流 → FAQ 三级检索(Redis → MySQL → BM25)
        → 未命中:策略选择(Direct/HyDE/SubQuery/Backtrack,带 5 轮历史)
        → BGE-M3 稠密+稀疏混合检索 Milvus(召回 20)→ bge-reranker 精排 Top-5(父块上下文)
        → DeepSeek 流式生成 → WebSocket 推送 → 落库(消息 + 来源引用)
```

- **危机干预**意图优先级最高:先于问候与 FAQ,响应只来自 `crisis_resources` 表(运营审核),模型不参与,每次触发写审计
- **父子块检索**:父块 1200 字供大模型上下文,子块 300 字为检索单元
- **引用来源**:FAQ 命中带 faq_id,RAG 回答展示来源文档标题

## 启动步骤

```bash
# 0. 前置:启动 Docker Desktop,然后
docker compose up -d          # Milvus(19531)/ Redis(6381)/ MySQL(3312)/ Attu(3011)

# 1. 环境(D:/CondaEnvs/edu_rag,Python 3.10)
D:/CondaEnvs/edu_rag/python.exe -m pip install pytest python-multipart   # 若未装

# 2. 初始化库表与种子数据(幂等)
D:/CondaEnvs/edu_rag/python.exe db/init_db.py

# 3. 导入 FAQ(1940 条 → MySQL + Redis 预热)
D:/CondaEnvs/edu_rag/python.exe ingestion/import_faq.py --clean
#    ⚠ 重复导入/更换数据时务必加 --clean(清空 faq 表 + Redis faq:* 缓存,避免旧数据残留)

# 4. 知识文档入库(165 篇 → 父子分块 → Milvus)
D:/CondaEnvs/edu_rag/python.exe ingestion/ingest_documents.py
#    单个文档: --doc-id MCCASE001  删除: --delete MCCASE001(幂等,可重复执行)

# 5. 训练意图分类器(仅首次;产物 models/bert_intent_classifier,CPU 约 10-20 分钟)
D:/CondaEnvs/edu_rag/python.exe scripts/train_intent_classifier.py

# 6. 启动服务
D:/CondaEnvs/edu_rag/python.exe app.py
#    聊天页 http://localhost:8000/   管理端 http://localhost:8000/admin
```

## 配置说明

- `config.ini`:MySQL/Redis/Milvus 连接、分块参数(parent 1200/child 300/重叠 50)、
  检索参数(召回 20/Top-5/BM25 阈值 0.2/精排阈值 0.3)、危机关键词表、意图模型路径
- `.env`:DeepSeek API(OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL)。
  `deepseek-flash` 已实测可用;若将来报模型名无效,改 `deepseek-chat` 即可
- 本地模型:BGE-M3 默认指向参考项目路径(config.ini 可改);
  bge-reranker-large 已复制到项目 `models/`(sentencepiece 不支持中文路径);
  bert-base-chinese 路径见 `[intent] bert_base_path`
- 管理端账号:admin / admin123(种子数据,请尽快修改;密码 sha256 加盐存储)

## 接口一览

| 接口 | 说明 |
| --- | --- |
| `GET /` `/admin` | 聊天页 / 管理端 |
| `GET /health` | mysql/redis/milvus/llm 健康状态 |
| `POST /api/create_session` `GET /api/sessions` `GET /api/history/{sid}` `DELETE /api/history/{sid}` | 会话管理 |
| `POST /api/query` | 非流式问答(联调用) |
| `WS /ws/chat` | 流式问答:发 `{"type":"question","question","session_id","audience"}`,收 `connected/intent/token/sources/done/error`,发 `{"type":"stop"}` 中断 |
| `/api/admin/*` | 管理端:登录 / FAQ CRUD / 文档上传·重索引·删除 / 状态 / 意图类别 / 审计(header `X-Admin-Token`) |

## 数据说明

- FAQ CSV 的 intent 词汇(咨询服务/情绪疏导/测评解读/心理科普/危机干预)与系统五类意图
  (咨询预约/情绪疏导/心理测试/心理健康/危机干预)的对应关系:咨询服务→咨询预约、
  测评解读→心理测试、心理科普→心理健康,导入与训练时自动转换
- 合成数据(source_type 为 synthetic_*)导入时自动置 review_status=approved;
  真实数据保留原始状态,需管理端人工审核
- audience 取值 public/counselor;督导案例库仅咨询师身份可见

## 验收清单(对齐 PRD 第 8 节)

运行 `D:/CondaEnvs/edu_rag/python.exe scripts/test_pipeline.py`,13 个场景全 PASS:

① 问候检测 ② 危机关键词优先 ③ 危机意图路由 ④ 意图五类识别 ⑤ FAQ Redis 缓存命中
⑥ FAQ BM25 命中 ⑦ 全未命中降级 ⑧ RAG 检索生成 ⑨ 5 轮上下文追问 ⑩ 会话隔离
⑪ 流式输出顺序 ⑫ 来源一致性 ⑬ 入库统计一致

另请在浏览器目检(自动化未覆盖):聊天页流式渲染/停止按钮、危机样式(红边警示)、
来源 chips、身份切换后案例可见性差异、移动端布局;管理端五个 tab 的增删改操作。

## 常见问题

- **端口冲突**:docker-compose.yml 已避开常用端口(Milvus 19531/Redis 6381/MySQL 3312),仍冲突时改映射左侧端口并同步 config.ini
- **首次启动慢**:BGE-M3 + 精排 + BERT 模型加载约 30-90 秒,属正常
- **Milvus 连不上**:确认 `docker ps` 四容器 Up;重灌数据需重建集合时执行 `python -c "from pymilvus import MilvusClient; MilvusClient(uri='http://localhost:19531').drop_collection('mindcare_kb')"` 后重新入库
- **FAQ 重复导入残留旧数据**:用 `--clean`(清空 faq 表 + Redis 缓存);文档重入库本身幂等(按 doc_id 先删后插)
- **危机热线**:种子数据为公开热线,均带"待运营核验"标记,上线前必须由运营定期核验更新(crisis_resources 表,管理端可维护)
- **AGENTS.md 中的数据库地址**(3311/smart_vote)为旧项目配置,本项目以 docker-compose.yml 与 config.ini 为准
