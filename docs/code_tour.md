# 项目代码逐模块教程

> 按**依赖顺序**阅读代码：先底层工具，再业务逻辑，最后 API 和前端。
> 建议边看边打开对应文件对照。

---

## 阅读顺序

```
① config.py / schemas.py      →  配置与数据结构
② tools/                      →  外部工具（arXiv 搜索、PDF、存储）
③ retrieval/                  →  检索管线（分块、嵌入、索引、混合检索）
④ llm/                        →  LLM 抽象层（客户端、prompts、JSON 解析）
⑤ agents/                     →  Agent 工作流（state、planner、search、reader、writer、verifier、graph）
⑥ api/                        →  FastAPI 端点
⑦ evaluation/                 →  评估体系
⑧ frontend/                   →  Streamlit 前端
```

---

## ① 基础层：config.py + schemas.py

### backend/config.py — 配置管理

**作用**：所有环境变量集中管理，全局唯一 `settings` 对象。

```python
from dotenv import load_dotenv
load_dotenv()  # 自动读取 .env 文件

class Settings:
    llm_provider = os.getenv("LLM_PROVIDER", "openai_compatible")
    llm_api_key = os.getenv("OPENAI_API_KEY", "")
    llm_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

settings = Settings()  # 全局单例
```

**设计要点**：
- 所有可配置项走环境变量（12-Factor App），不硬编码
- `load_dotenv()` 在模块加载时执行，保证 import 时配置就绪
- 每个变量有合理默认值，空 .env 也能启动

**怎么用**：任何文件里 `from backend.config import settings` 就能读到配置。

---

### backend/schemas.py — 数据模型

**作用**：项目所有请求/响应的数据结构定义，基于 Pydantic v2。

```python
class Paper(BaseModel):
    paper_id: str         # "arxiv:2305.18290"
    title: str
    authors: list[str]
    abstract: str
    published: str        # "2024-01-15"
    url: str
    pdf_url: str
    source: str = "arxiv"
    categories: list[str] = []
    metadata: dict = {}

class PaperChunk(BaseModel):
    chunk_id: str         # "arxiv:2305.18290_chunk_0"
    paper_id: str
    title: str
    section: str = ""
    text: str
    token_count: int = 0  # tiktoken 算出来的

class ResearchRunRequest(BaseModel):
    topic: str
    max_papers: int = Field(default=10, ge=1, le=50)
    include_pdf: bool = False
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$")

class ResearchRunResponse(BaseModel):
    topic: str
    report: str
    papers: list[Paper] = []
    citations: list[str] = []
    trace: list[AgentTraceStep] = []
    metrics: dict = {}

class AgentTraceStep(BaseModel):
    step_id: str
    agent_name: str
    action: str
    input_summary: str = ""
    output_summary: str = ""
    success: bool = True
    error: str = ""
    latency_seconds: float = 0.0
```

**为什么用 Pydantic 而不是 dataclass？**
- FastAPI 自动用 Pydantic 做请求校验和响应序列化
- `Field(default=..., ge=1)` 自带校验规则
- `.model_dump_json()` 直接序列化 JSON
- `model_validate_json()` 从 JSON 重建对象

---

## ② 工具层：tools/

### backend/tools/arxiv_search.py — arXiv 论文搜索

**作用**：调 arXiv API 搜论文，把结果转成统一的 Paper 对象。

```python
def search_arxiv(query, max_results=10, sort_by=arxiv.SortCriterion.Relevance):
    # 1. 空查询保护
    if not query.strip():
        return []
    
    # 2. 创建 arXiv client（自动重试 3 次，间隔 3 秒）
    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
    
    # 3. 执行搜索
    search = arxiv.Search(query=query.strip(), max_results=max_results)
    papers = []
    for result in client.results(search):
        papers.append(_normalize_arxiv_result(result))
    
    return papers

def _normalize_arxiv_result(result: arxiv.Result) -> Paper:
    """把 arxiv 的 Result 对象转成我们的 Paper 模型"""
    paper_id = f"arxiv:{result.get_short_id()}"  # 统一 ID 格式
    return Paper(
        paper_id=paper_id,
        title=result.title.strip(),
        authors=[a.name for a in result.authors],
        abstract=result.summary.strip(),
        published=result.published.strftime("%Y-%m-%d"),
        url=result.entry_id,
        pdf_url=result.pdf_url or f"https://arxiv.org/pdf/{paper_id.split(':')[1]}",
        source="arxiv",
        categories=result.categories,
    )
```

**关键细节**：
- `arxiv.Client(page_size=..., delay_seconds=3, num_retries=3)` — arXiv API 有频率限制，必须做延迟和重试
- `result.get_short_id()` 兼容新旧 arXiv ID 格式（新: `2305.18290`，旧: `quant-ph/0201082`）
- 每个 `arxiv.Result` 逐条做异常保护，一条解析失败不影响其他结果

---

### backend/tools/paper_store.py — JSONL 存储

**作用**：本地论文和 chunk 的持久化。用 JSONL（每行一条 JSON）而不是数据库。

```python
class PaperStore:
    PAPERS_PATH = "data/papers/papers.jsonl"
    CHUNKS_PATH = "data/papers/chunks.jsonl"
    
    def add_papers(self, papers: list[Paper]):
        """追加写入，不覆盖已有文件"""
        with open(self.PAPERS_PATH, "a") as f:
            for p in papers:
                f.write(p.model_dump_json() + "\n")
    
    def list_papers(self) -> list[Paper]:
        """读取全部论文"""
        papers = []
        with open(self.PAPERS_PATH) as f:
            for line in f:
                papers.append(Paper.model_validate_json(line))
        return papers
    
    def add_chunks(self, chunks: list[PaperChunk]):
        """追加写入 chunks"""
        with open(self.CHUNKS_PATH, "a") as f:
            for c in chunks:
                f.write(c.model_dump_json() + "\n")
```

**为什么 JSONL 而不是 SQLite？**
- 纯文本，VS Code 直接打开看
- 追加写入 O(1)，适合流式添加论文
- PaperStore 只是存储层，不负责索引——索引在 FAISS/BM25 里
- MVP 几千篇论文完全够用

---

### backend/tools/pdf_parser.py — PDF 解析

**作用**：从 URL 或文件解析 PDF 内容（PyMuPDF）。

```python
import fitz  # PyMuPDF

def parse_pdf_from_url(pdf_url: str) -> dict:
    """下载 PDF → 解析文本 → 返回"""
    MAX_SIZE = 50 * 1024 * 1024  # 50MB 限制
    timeout = httpx.Timeout(30.0)
    
    resp = httpx.get(pdf_url, timeout=timeout, follow_redirects=True)
    content_length = int(resp.headers.get("content-length", 0))
    if content_length > MAX_SIZE:
        return {"success": False, "error": "PDF too large"}
    
    doc = fitz.open(stream=resp.content, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    
    return {"success": True, "text": text, "pages": len(doc)}
```

**关键设计**：
- 50MB 大小限制 + 30 秒超时，防止大 PDF 拖死系统
- 解析失败返回 `{"success": false, "error": "..."}`——调用方据此做降级

---

## ③ 检索层：retrieval/

### backend/retrieval/chunking.py — 文本分块

**作用**：论文文本 → 带 metadata 的 chunk 列表。

**两种策略**：

**Fixed-size chunking：**
```python
def chunk_fixed_size(text, paper_id, title, chunk_size=512, chunk_overlap=64):
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    step = max(chunk_size - chunk_overlap, 1)  # 步长，防止死循环
    
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_text = enc.decode(tokens[start:end])
        
        chunks.append(PaperChunk(
            chunk_id=f"{paper_id}_chunk_{len(chunks)}",
            paper_id=paper_id,
            text=chunk_text,
            token_count=end - start,
        ))
        start += step
```

**Paragraph-aware chunking：**
```python
def chunk_paragraph(text, paper_id, title, max_tokens=512):
    paragraphs = text.split("\n\n")  # 按自然段落切
    
    current = ""
    for para in paragraphs:
        combined = current + "\n\n" + para
        if current and count_tokens(combined) > max_tokens:
            chunks.append(make_chunk(current))  # 段落合并到 max_tokens
            current = para
        else:
            current = combined
    
    # 超长段落 → 降级为 fixed-size chunking
    if count_tokens(current) > max_tokens:
        chunks.extend(chunk_fixed_size(current, ...))
```

**分块策略对比：**

| 策略 | 优点 | 缺点 | 适用场景 |
|------|------|------|---------|
| fixed | 简单、统一、可预测 | 可能切断句子 | 全文 PDF |
| paragraph | 保留语义边界 | 长度不均 | 摘要、结构化文本 |

**chunk_size=512, overlap=64 为什么是这个值？**
- 512 tokens ≈ 380 英文词，足够表达一个完整观点
- 64 tokens overlap 保证切分边界附近的信息不丢失
- 这个值和 LLM context window 匹配（GPT-4 的 chunk size 常设为 context 的 1/8）

---

### backend/retrieval/embeddings.py — 文本向量化

```python
from sentence_transformers import SentenceTransformer

_model = None  # 懒加载，模块加载时不初始化

def get_embedding(text: str) -> list[float]:
    global _model
    if _model is None:
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    
    vec = _model.encode([text], normalize_embeddings=True)
    return vec[0].tolist()
```

**懒加载设计**：`SentenceTransformer` 加载模型需要 2-3 秒和几百 MB 内存。第一次调用时才加载，而不是 import 时。

**all-MiniLM-L6-v2**：
- 输出 384 维向量（小，但语义质量好）
- 速度：CPU 上每秒几百个文本
- 如果硬件允许，可换成 `BAAI/bge-base-en-v1.5`（768 维，精度更高）

---

### backend/retrieval/dense_index.py — FAISS 稠密索引

```python
import faiss
import numpy as np

class DenseIndex:
    def __init__(self, dimension: int = 384):
        # IndexFlatIP = 内积（配合归一化 = 余弦相似度）
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[PaperChunk] = []
    
    def add(self, chunks: list[PaperChunk]):
        vectors = np.array([get_embedding(c.text) for c in chunks], dtype=np.float32)
        faiss.normalize_L2(vectors)          # L2 归一化 → 内积 = 余弦相似度
        self.index.add(vectors)
        self.chunks.extend(chunks)
    
    def search(self, query: str, top_k: int = 10):
        vec = np.array([get_embedding(query)], dtype=np.float32)
        faiss.normalize_L2(vec)
        scores, indices = self.index.search(vec, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results
```

**FAISS 为什么选 IndexFlatIP？**
- `IndexFlatIP` = 暴力计算所有向量内积，100% 精确
- 小规模（<10 万条）足够快
- 数据大了可换 `IndexIVFFlat`（近似搜索，快 10-100 倍，损失 5% 精度）

---

### backend/retrieval/bm25_index.py — BM25 稀疏索引

```python
from rank_bm25 import BM25Okapi

class BM25Index:
    def add(self, chunks: list[PaperChunk]):
        self.corpus = chunks
        tokenized = [simple_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
    
    def search(self, query: str, top_k: int = 10):
        tokenized_query = simple_tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return [(self.corpus[i], float(s)) for i, s in indexed[:top_k]]
```

**为什么还要 BM25？**
- 语义检索擅长同义词匹配（"car" ≈ "vehicle"）
- BM25 擅长精确匹配（"LLaMA-3.1-70B"、论文 ID）
- 两种检索互补，融合后效果更好

---

### backend/retrieval/hybrid_retriever.py — 混合检索融合

**核心——分数归一化 + 加权融合：**

```python
class HybridRetriever:
    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha          # 稠密检索权重
        self.dense = DenseIndex()
        self.bm25 = BM25Index()
    
    def add_chunks(self, chunks):
        self.dense.add(chunks)
        self.bm25.add(chunks)
    
    def search(self, query, top_k=10):
        # 分别检索
        dense_results = self.dense.search(query, top_k * 2)
        bm25_results = self.bm25.search(query, top_k * 2)
        
        # Min-Max 归一化
        def normalize(results):
            scores = [s for _, s in results]
            min_s, max_s = min(scores), max(scores)
            if max_s == min_s:
                return [(c, 0.5) for c, _ in results]
            return [(c, (s - min_s) / (max_s - min_s)) for c, s in results]
        
        norm_dense = normalize(dense_results)
        norm_bm25 = normalize(bm25_results)
        
        # 加权融合：hybrid = α*dense + (1-α)*bm25
        fused = {}
        for chunk, score in norm_dense:
            fused[chunk.chunk_id] = {"chunk": chunk, "score": score * self.alpha}
        for chunk, score in norm_bm25:
            if chunk.chunk_id in fused:
                fused[chunk.chunk_id]["score"] += score * (1 - self.alpha)
            else:
                fused[chunk.chunk_id] = {"chunk": chunk, "score": score * (1 - self.alpha)}
        
        # 排序取 Top-K
        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        return [(r["chunk"], r["score"]) for r in ranked[:top_k]]
```

**为什么先分别搜再融合？**
- 稠密和稀疏检索的分数尺度不同（余弦相似度 [-1, 1]，BM25 [0, ∞)），不能直接加
- Min-Max 归一化把两个分数压到 [0, 1]，然后加权求和
- 分别搜 top_k*2 → 融合 → 取 top_k：先保留更多候选，融合后再截断

**α=0.6 代表什么？**
- 60% 权重给语义匹配（dense），40% 给关键词匹配（BM25）
- 如果是精确术语搜索（比如搜 "arXiv:2305.18290"），α=0.3 更好
- 可以做成 per-query 动态调整

---

## ④ LLM 抽象层：llm/

### backend/llm/base.py — LLM 客户端接口

```python
class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, messages, temperature=0.2, max_tokens=2048) -> str:
        """纯文本生成"""
    
    @abstractmethod
    def generate_json(self, messages, schema_hint="", temperature=0.0) -> dict:
        """结构化 JSON 生成"""
```

---

### backend/llm/openai_compatible.py — OpenAI 兼容客户端

```python
from openai import OpenAI

class OpenAICompatibleClient(BaseLLMClient):
    def __init__(self, api_key, base_url, model):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
    
    def generate(self, messages, temperature=0.2, max_tokens=2048):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
    
    def generate_json(self, messages, schema_hint="", temperature=0.0):
        # 和 generate 一样调用，但用 json_utils 提取 JSON
        raw = self.generate(messages, temperature=temperature)
        return extract_json_from_llm_output(raw)
```

**为什么 generate_json 不设置 response_format={"type": "json_object"}？**
- 不是所有 model 支持（DeepSeek 不支持 structured output）
- 所以我们用自己的 `json_utils.py` 做万能 JSON 提取

---

### backend/llm/json_utils.py — JSON 提取（4 层策略）

```python
def extract_json_from_llm_output(text: str) -> dict:
    """从 LLM 输出中提取 JSON——4 层降级策略"""
    
    # Level 1: 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Level 2: 提取 ```json ... ``` 代码块
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Level 3: 修复截断 JSON
    fixed = _try_fix_truncated_json(text)
    if fixed:
        return fixed
    
    # Level 4: 正则提取 key-value
    result = {}
    for match in re.finditer(r'"(\w+)":\s*"([^"]+)"', text):
        result[match.group(1)] = match.group(2)
    return result if result else {"error": "no json found"}
```

**为什么需要这么复杂？**
> LLM 生成的 JSON 总是有各种问题：多余的说明文字、markdown 代码块、JSON 被截断、key 没引号。没有这层保护，Agent 工作流会频繁断裂。

---

### backend/llm/prompts.py — 提示模板

**Planner 模板：**
```python
PLANNER_SYSTEM_PROMPT = """You are a research planning assistant. ...
Output a JSON object with:
- "search_queries": 3-5 search queries
- "subquestions": 3-5 subquestions
- "selection_criteria": criteria for paper selection"""

PLANNER_HUMAN_TEMPLATE = """Research topic: {topic}
Depth: {depth}
Generate search queries, subquestions, and selection criteria."""
```

**Writer 模板：**
```python
WRITER_SYSTEM_PROMPT = """You are a research report writer. ...
IMPORTANT: Only cite papers that are present in the provided paper list.
Cite papers using [arxiv:XXXX.XXXXX] format."""
```

**Verifier 模板：**
```python
VERIFIER_SYSTEM_PROMPT = """You are a claim verifier. ...
Classify each claim as: supported, partially_supported, or unsupported.
Return JSON: {"claims": [{"claim": "...", "verdict": "...", "evidence": "..."}]}"""
```

**关键约束**：Writer 的 prompt 明确限制 "Only cite papers in the provided list"——这是防 citation hallucination 的第一道防线。

---

### backend/llm/__init__.py — 客户端工厂

```python
def get_llm_client() -> BaseLLMClient:
    provider = settings.llm_provider
    if provider in ("openai_compatible", "deepseek", "qwen"):
        return OpenAICompatibleClient(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )
    raise ValueError(f"Unsupported provider: {provider}")
```

---

## ⑤ Agent 工作流：agents/

### backend/agents/state.py — 工作流状态

```python
class ResearchState(TypedDict):
    topic: str
    depth: str
    max_papers: int
    include_pdf: bool
    search_queries: list[str]
    papers: list[dict]
    chunks: list[dict]
    evidence: list[dict]
    draft_report: str
    final_report: str
    citations: list[str]
    trace: list[dict]
    errors: list[str]
    metrics: dict

def make_initial_state(topic, depth="standard", max_papers=10, include_pdf=False):
    return {
        "topic": topic,
        "depth": depth,
        "max_papers": max_papers,
        "include_pdf": include_pdf,
        "search_queries": [],
        "papers": [],
        "chunks": [],
        "evidence": [],
        "draft_report": "",
        "final_report": "",
        "citations": [],
        "trace": [],
        "errors": [],
        "metrics": {},
    }

def record_trace(state, agent_name, action, input_summary="", output_summary="",
                 success=True, error="", latency_seconds=0):
    state["trace"].append({
        "step_id": f"{agent_name}_{len(state['trace'])}",
        "agent_name": agent_name,
        "action": action,
        "input_summary": input_summary,
        "output_summary": output_summary,
        "success": success,
        "error": error,
        "latency_seconds": round(latency_seconds, 3),
    })
```

**TypedDict 的好处**：
- 比普通 dict 有类型提示
- 比 dataclass 更灵活——LangGraph 的 StateGraph 要求 state 是 dict
- 每个 Agent 节点可以只修改自己需要的字段

---

### backend/agents/graph.py — LangGraph 编排

```python
from langgraph.graph import END, StateGraph

class ResearchWorkflow:
    def __init__(self, llm_client):
        self.llm = llm_client
        self._graph = self._build_graph()
    
    def _build_graph(self):
        graph = StateGraph(ResearchState)
        
        graph.add_node("planner", lambda s: planner_node(s, self.llm))
        graph.add_node("search", search_agent_node)
        graph.add_node("reader", reader_agent_node)
        graph.add_node("writer", lambda s: writer_agent_node(s, self.llm))
        graph.add_node("verifier", lambda s: verifier_agent_node(s, self.llm))
        
        graph.set_entry_point("planner")
        graph.add_edge("planner", "search")
        graph.add_edge("search", "reader")
        graph.add_edge("reader", "writer")
        graph.add_edge("writer", "verifier")
        graph.add_edge("verifier", END)
        
        return graph.compile()
    
    def run(self, topic, depth="standard", max_papers=10, include_pdf=False):
        initial_state = make_initial_state(topic, depth, max_papers, include_pdf)
        final_state = self._graph.invoke(initial_state)
        return final_state
```

**LangGraph 的 StateGraph 工作方式**：
1. 定义节点（node）：每个节点是一个函数，输入 state，输出修改后的 state
2. 定义边（edge）：决定执行顺序
3. `graph.compile()` → 编译成可执行图
4. `graph.invoke(initial_state)` → 从 entry_point 开始，沿边走，直到 END

**当前是线性流水线**，可以升级到条件分支：
```python
graph.add_conditional_edges("search", router, {
    "enough_papers": "reader",
    "need_more": "planner",  # 论文太少就回去重新规划
})
```

---

### backend/agents/planner.py — 规划节点

```python
def planner_node(state: ResearchState, llm) -> ResearchState:
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": PLANNER_HUMAN_TEMPLATE.format(
            topic=state["topic"], depth=state["depth"]
        )},
    ]
    
    try:
        plan = llm.generate_json(messages, schema_hint="search_queries, subquestions")
        queries = plan.get("search_queries", [])
        state["search_queries"] = queries if queries else [state["topic"]]
    except Exception as e:
        state["errors"].append(f"planner: {e}")
        state["search_queries"] = [state["topic"]]  # Fallback
    
    record_trace(state, "planner", "generate_plan", ...)
    return state
```

**Fallback 设计**：LLM 可能失败或返回空，直接拿原始 topic 当搜索词，保证流程不中断。

---

### backend/agents/search_agent.py — 搜索节点

```python
def search_agent_node(state: ResearchState) -> ResearchState:
    all_papers = []
    seen_ids = set()
    
    for query in state["search_queries"]:
        try:
            papers = search_arxiv(query, max_results=state["max_papers"] // max(len(queries), 1))
            for p in papers:
                if p.paper_id not in seen_ids:
                    seen_ids.add(p.paper_id)
                    all_papers.append(p)
        except Exception as e:
            state["errors"].append(f"Search failed for '{query}': {e}")
    
    state["papers"] = all_papers[:state["max_papers"]]
    return state
```

**每个搜索词搜多少篇？**：`max_papers / len(queries)`，均匀分配配额，总结果不超过用户指定的上限。

---

### backend/agents/reader_agent.py — 阅读节点

```python
def reader_agent_node(state: ResearchState) -> ResearchState:
    all_chunks = []
    
    for paper in state["papers"]:
        # 1. abstract 做 paragraph chunking
        chunks = chunk_paragraph(paper["abstract"], paper["paper_id"], paper["title"])
        all_chunks.extend(chunks)
        
        # 2. 可选：PDF 全文
        if state["include_pdf"]:
            try:
                pdf_text = parse_pdf_from_url(paper["pdf_url"])
                if pdf_text["success"]:
                    pdf_chunks = chunk_fixed_size(pdf_text["text"], ...)
                    all_chunks.extend(pdf_chunks)
            except Exception as e:
                state["errors"].append(f"PDF parse failed: {e}")
                # 非致命错误，继续处理下一篇
    
    # 3. 写入 paper store
    store = PaperStore()
    store.add_chunks(all_chunks)
    
    # 4. 建混合检索索引
    retriever = HybridRetriever()
    retriever.add_chunks(all_chunks)
    
    state["chunks"] = all_chunks
    return state
```

**PDF 解析失败 = 非致命错误**：不阻断流程，降级为只有 abstract。

---

### backend/agents/writer_agent.py — 写作节点

```python
def writer_agent_node(state: ResearchState, llm) -> ResearchState:
    # 1. 用 hybrid retriever 检索 evidence
    retriever = HybridRetriever()
    retriever.add_chunks(state["chunks"])
    evidence = retriever.search(state["topic"], top_k=10)
    
    # 2. 格式化 evidence + paper list
    evidence_text = format_evidence(evidence)
    paper_list_text = format_papers(state["papers"])
    
    # 3. LLM 生成
    messages = [
        {"role": "system", "content": WRITER_SYSTEM_PROMPT},
        {"role": "user", "content": WRITER_HUMAN_TEMPLATE.format(
            topic=state["topic"],
            paper_list=paper_list_text,
            evidence=evidence_text,
        )},
    ]
    report = llm.generate(messages, temperature=0.3, max_tokens=4096)
    
    # 4. 提取并验证引用
    citations = extract_citations(report)
    valid_ids = {p["paper_id"] for p in state["papers"]}
    state["citations"] = [c for c in citations if c in valid_ids]
    
    state["final_report"] = report
    return state
```

**两个关键设计**：
- **检索在 Writer 节点做**：而不是在 Reader 做。因为 Writer 知道要写什么，query 更精准
- **后处理验证引用**：prompt 约束不够，必须在代码层再做一次过滤

---

### backend/agents/verifier_agent.py — 验证节点

```python
def verifier_agent_node(state: ResearchState, llm) -> ResearchState:
    report = state.get("final_report", "")
    sentences = split_into_sentences(report)
    evidence_texts = [c["text"] for c in state.get("chunks", [])]
    
    unsupported = 0
    for sent in sentences:
        score = keyword_overlap_score(sent, evidence_texts)
        if score < 0.15:  # threshold
            unsupported += 1
            state["errors"].append(f"Unsupported: {sent[:80]}...")
    
    # 可选：LLM-level 验证
    # llm.generate_json(verifier_prompt) ...
    
    return state
```

---

## ⑥ API 层：api/

### backend/api/routes_health.py

最简单——纯探活。

```python
@router.get("/health")
def health():
    return {"status": "ok", "version": settings.version}
```

---

### backend/api/routes_papers.py

```python
@router.post("/papers/search", response_model=SearchResponse)
def search_papers(request: SearchRequest):
    papers = search_arxiv(request.query, max_results=request.max_results)
    return SearchResponse(papers=papers)
```

---

### backend/api/routes_research.py — 核心业务端点

**POST /research/run：**
```python
@router.post("/research/run", response_model=ResearchRunResponse)
def run_research(request: ResearchRunRequest):
    # 1. 校验 API key
    if not settings.llm_api_key:
        raise HTTPException(500, "API key not configured")
    
    # 2. 创建 LLM 和 workflow
    llm = get_llm_client()
    workflow = ResearchWorkflow(llm)
    
    # 3. 运行
    result = workflow.run(
        topic=request.topic,
        depth=request.depth,
        max_papers=request.max_papers,
        include_pdf=request.include_pdf,
    )
    
    # 4. 转响应格式
    return _state_to_response(result)
```

**POST /research/ask：**
```python
@router.post("/research/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    # 1. 从 store 加载 chunks
    store = PaperStore()
    chunks = store.get_all_chunks()
    
    # 2. 建检索器
    retriever = HybridRetriever()
    retriever.add_chunks(chunks)
    results = retriever.search(request.question, top_k=request.top_k)
    
    # 3. 证据拼 prompt → LLM 生成
    evidence_text = format_evidence(results)
    messages = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": QA_HUMAN_TEMPLATE.format(
            question=request.question, evidence_text=evidence_text
        )},
    ]
    answer = llm.generate(messages)
    
    return AskResponse(answer=answer, evidence=evidence_chunks, confidence=confidence)
```

---

### backend/api/routes_eval.py

```python
@router.post("/eval/run", response_model=EvalResponse)
def run_evaluation(request: EvalRequest):
    # 1. 加载 eval 数据
    # 2. 跑检索评估（RetrievalEvaluator）
    # 3. 跑引用评估（CitationEvaluator）
    # 4. 跑幻觉评估（HallucinationEvaluator）
    # 5. 返回聚合指标
    
    return EvalResponse(
        retrieval_recall_at_k=...,
        retrieval_precision_at_k=...,
        citation_accuracy=...,
        unsupported_claim_rate=...,
        tool_success_rate=...,
        latency_seconds=...,
        notes="...",
    )
```

---

## ⑦ 评估层：evaluation/

### backend/evaluation/metrics.py — 指标公式

```python
def retrieval_recall_at_k(retrieved_ids, relevant_ids, k):
    """相关文档被召回的比例"""
    if not relevant_ids:
        return 0.0
    retrieved_at_k = set(retrieved_ids[:k])
    return len(retrieved_at_k & relevant_ids) / len(relevant_ids)

def retrieval_precision_at_k(retrieved_ids, relevant_ids, k):
    """Top-K 中相关文档的比例"""
    if k == 0:
        return 0.0
    retrieved_at_k = set(retrieved_ids[:k])
    return len(retrieved_at_k & relevant_ids) / k

def citation_accuracy(cited_ids, indexed_ids, evidence_ids=None):
    """引用中真实论文的比例"""
    valid = sum(1 for c in cited_ids if c in indexed_ids)
    return valid / len(cited_ids) if cited_ids else 0.0

def unsupported_claim_rate(total_claims, unsupported_claims):
    """无证据支持的句子比例"""
    return unsupported_claims / total_claims if total_claims else 0.0

def tool_success_rate(total_calls, successful_calls):
    """工具调用成功率"""
    return successful_calls / total_calls if total_calls else 0.0
```

---

### backend/evaluation/hallucination_eval.py — 幻觉检测

```python
def split_into_sentences(text: str) -> list[str]:
    """按 . ! ? 分句"""
    return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

def keyword_overlap_score(sentence: str, evidence_texts: list[str]) -> float:
    """句子的词在 evidence 中出现比例"""
    stopwords = {"the", "a", "an", "of", "in", "to", "is", "was", "are", ...}
    tokens = [w.lower() for w in sentence.split() if w.lower() not in stopwords]
    if not tokens:
        return 0.0
    
    evidence = " ".join(evidence_texts).lower()
    matches = sum(1 for t in tokens if t in evidence)
    return matches / len(tokens)
```

---

### backend/evaluation/judge.py — LLM 裁判

```python
class LLMJudge:
    def evaluate(self, question, answer, evidence_text):
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_HUMAN_TEMPLATE.format(
                question=question, answer=answer, evidence=evidence_text
            )},
        ]
        result = self.llm.generate_json(messages)
        return result  # {overall_score, correctness, faithfulness, completeness, explanation}
```

**LLM Judge 打分的维度**：
- correctness（1-5）：内容是否正确
- faithfulness（1-5）：是否忠实于 evidence
- completeness（1-5）：是否完整回答问题
- overall_score（1-5）：综合得分

---

## ⑧ 前端：frontend/

### frontend/streamlit_app.py

```python
st.set_page_config(page_title="Agentic Research Assistant", layout="wide")

# Sidebar: 连接配置
API_BASE_URL = "http://localhost:8000"

# 3 个标签页
tabs = st.tabs(["🔬 Research Report", "💬 Paper QA", "📊 Evaluation"])

with tabs[0]:
    # 输入：topic, max_papers, include_pdf, depth
    # 调用 POST /research/run
    # 显示：report + papers table + trace + metrics

with tabs[1]:
    # 输入：question, top_k
    # 调用 POST /research/ask
    # 显示：answer + evidence + confidence + warnings

with tabs[2]:
    # 输入：eval_file, top_k
    # 调用 POST /eval/run
    # 显示：metric table + notes + 下载
```

### frontend/components.py

UI 组件化设计：
- `metric_card()`：带颜色的指标卡片
- `display_trace()`：展开式 trace 展示
- `display_papers_table()`：论文可展开表格
- `display_evidence()`：evidence 分段展示
- `display_metrics()`：评估指标三列布局

---

## 文件依赖关系图

```
config.py ←── 被所有模块引用
   │
schemas.py ←── 被所有模块引用（定义 Paper, PaperChunk 等）
   │
   ├── tools/arxiv_search.py  ──── 用 Paper 模型
   ├── tools/paper_store.py   ──── 用 Paper/PaperChunk
   ├── tools/pdf_parser.py    ──── 独立工具
   │
   ├── retrieval/chunking.py  ──── 用 PaperChunk
   ├── retrieval/embeddings.py ──── 独立工具
   ├── retrieval/dense_index.py ── 用 embeddings + chunking
   ├── retrieval/bm25_index.py ─── 独立工具
   ├── retrieval/hybrid_retriever.py ── 用 dense + bm25
   │
   ├── llm/base.py ────────── 抽象接口
   ├── llm/openai_compatible.py ── 实现 LLM client
   ├── llm/prompts.py ─────── 模板
   ├── llm/json_utils.py ──── 独立工具
   │
   ├── agents/state.py ────── 用 TypedDict
   ├── agents/planner.py ──── 用 llm + prompts
   ├── agents/search_agent.py ── 用 arxiv_search
   ├── agents/reader_agent.py ── 用 chunking + paper_store
   ├── agents/writer_agent.py ── 用 hybrid_retriever + prompts + llm
   ├── agents/verifier_agent.py ── 用 hallucination_eval + llm
   ├── agents/graph.py ────── 编排所有 agent 节点
   │
   ├── api/routes_health.py
   ├── api/routes_papers.py ── 用 arxiv_search
   ├── api/routes_research.py ── 用 agents/graph + llm + paper_store
   ├── api/routes_eval.py ──── 用 evaluation/*
   │
   ├── evaluation/metrics.py
   ├── evaluation/retrieval_eval.py ── 用 metrics + hybrid_retriever
   ├── evaluation/citation_eval.py ─── 用 metrics
   ├── evaluation/hallucination_eval.py
   ├── evaluation/judge.py ─────────── 用 llm
   └── evaluation/run_eval.py ──────── 用所有 evaluation 模块

frontend/ ──── 调用 FastAPI 端点（HTTP）
scripts/  ──── 直接 import backend 模块
```

---

## 推荐学习路径

1. **先跑通**：`python scripts/run_research_task.py --topic "LLM agents" --max-papers 2`
2. **看输出**：终端打印的报告 + trace，理解每一步做了什么
3. **通读代码**：按本文档的顺序从 ① 到 ⑧
4. **断点调试**：在 `practice.ipynb` 里逐 cell 运行，看每个函数的输入输出
5. **改代码试**：比如改 `retrieval_alpha` 看检索结果怎么变
6. **加测试**：看懂一个模块后，自己写个测试用例
