# 設計一個知識庫 Q&A 機器人(修訂版 · Fan-out 雙策略)

> 本版相對原始 spec 的主要差異:不再二選一,而是**同時實作策略 A 與 B**,
> 由 `/chat` 一次 query 並排跑兩條 pipeline、回傳兩份結果供對照。
> 另外補上原本模糊或缺漏的決定(sectioning、slug、index schema、gate 等)。

## 系統需求

建立一個基於小型 Markdown 知識庫的問答機器人:

- Repo 中提供範例 `.md` 文件,放在 `docs/` 目錄下(heading 需固定,見「範例文件」)
- 系統會從這些文件建立索引
- **同時實作兩種策略,並以 fan-out 方式並排比較:**
  - 策略 A(Markdown KB)產生一個可檢查的 `.kb/index.json`
  - 策略 B(Vector RAG)將 FAISS 索引持久化於 `.kb/faiss_index/`
- 使用者透過 API 提問;同一個 query 會**同時**跑過兩條 pipeline
- 回答必須根據已索引的文件內容產生
- 回答必須使用 `filename#heading` 的格式引用來源(slug 規則見下)
- 如果某策略在知識庫中找不到相關答案,該策略應回覆「無法確認」,而不是硬生引用

## 共用約定 vs 各自獨立

為了讓兩條策略的結果可以並排對照,先界定哪些**必須一致**、哪些**刻意不同**:

**共用(兩策略必須一致,否則比起來沒有意義):**

- `docs/*.md` 來源檔
- slug / anchor 規則
- grounding 與引用格式
- response 中每個策略 sub-object 的形狀

**各自獨立(這正是要觀察的差異):**

- 文件如何切分:A 用 heading section、B 用 chunk
- 檢索方式:A 用 BM25 關鍵字、B 用向量語意
- 分數門檻:各自設定,**不需要**換算到同一個 scale

## 範例文件

`docs/` 至少包含以下文件與固定 heading(引用 anchor 由 heading 推導):

- `refund_policy.md`,含 heading `Refund Timeline`
- `account_help.md`,含 heading `Change Email Address`

## Slug / anchor 規則

從 heading 文字推導 anchor,採 GitHub-style:轉小寫 → 移除標點 → 空白轉 `-`。

- `Refund Timeline` → `refund-timeline`
- `Change Email Address` → `change-email-address`

兩策略共用此規則。引用正確性以此為準。

## 策略 A:Markdown KB

```text
Markdown files -> heading sections -> section index -> BM25 keyword search -> raw Markdown context -> LLM answer
```

受 Karpathy-style LLM knowledge base pattern 啟發:使用純 Markdown、明確索引,以及讓 LLM 可閱讀的上下文,而非 embeddings。

**Sectioning 規則:**

- 以 heading 為界,每個 heading 起一個 section,內容延伸到下一個「同級或更高級」heading 為止
- 第一個 heading 之前的內容歸入一個 preamble section(或忽略,需在實作中明確擇一)
- 巢狀 heading(如 H2 下的 H3)各自獨立成 section
- `# H1`(檔名標題)也算一個可被引用的 section

**`.kb/index.json` schema(每個 section 一筆):**

```json
{
  "file": "refund_policy.md",
  "heading": "Refund Timeline",
  "anchor": "refund-timeline",
  "level": 2,
  "body": "原始 Markdown 內文(餵給 LLM 用)...",
  "tokens": ["refund", "timeline", "..."]
}
```

**BM25 設定:**

- tokenize:轉小寫、按非英數字切詞、(可選)去 stopword
- 參數:`k1=1.5`、`b=0.75`
- heading 命中建議加權(heading term 權重 > body term)

## 策略 B:Vector RAG

```text
Markdown files -> chunks -> embeddings -> vector search -> retrieved context -> LLM answer
```

傳統 RAG 路線:語意檢索、embeddings、向量資料庫。

**Chunking 設定:**

- chunk size ≈ 500 tokens、overlap ≈ 50 tokens
- 每個 chunk 保留來源 `file` 與最接近的 `heading`,供引用使用

**`.kb/faiss_index/` 持久化:**

- FAISS index 檔
- `metadata.json`:`chunk_id -> {file, heading, anchor, text}`

## 「無法確認」的判定

**統一順序:先檢索 gate,再呼叫 LLM。** 兩策略共用此流程,各自帶自己的 threshold。

1. 取得該策略最佳檢索結果的分數
2. 若分數 `< threshold`:該策略**直接回「無法確認」,不呼叫 LLM**
3. 若通過:把 context 餵給 LLM,prompt 要求「只能依據 context 作答、附 `filename#heading` 引用、無法回答時也回無法確認」
4. 判定權威只在 gate;LLM 只在有 context 時負責生成

**策略 A(BM25)的 gate 建議:**

- BM25 分數無上界且隨語料浮動,單一寫死 floor 較脆
- 但真正 out-of-scope 的 query(如「附近餐廳」)與知識庫幾乎無詞彙重疊,分數會接近 0,floor 自然能擋掉
- 失敗模式是「字面偶然重疊」;因此建議 **floor +(top-1 與 top-2 的 margin)**,並用已知 OOS 測試題校準 floor

**策略 B(向量)的 gate 建議:**

- cosine 相似度大致落在 0~1,可直接設下界(例 `0.78`),同樣用 OOS 題校準

## API 與回應格式

- `GET /health` → `200`、`{"status": "ok"}`
- `POST /index` → 建立**兩套**索引,回 `{"files_indexed": N, "markdown_sections": M, "vector_chunks": K}`
- `POST /chat` → fan-out,回兩份結果:

```json
{
  "query": "How long do refunds take?",
  "markdown": {
    "answer": "...",
    "grounded": true,
    "confidence": 0.0,
    "sources": [
      {"file": "refund_policy.md", "heading": "Refund Timeline", "anchor": "refund-timeline"}
    ]
  },
  "vector": {
    "answer": "...",
    "grounded": true,
    "confidence": 0.0,
    "sources": ["..."]
  }
}
```

**未建立索引時:** 回 `200` 但帶明確狀態(如 `{"status": "not_indexed"}`),或回 `409`,讓 client 能區分「系統尚未準備好」與「正常回答」。(原本只說回 200 並「指出未索引」,語意較模糊)

**啟動行為:** server 啟動時嘗試載入 `.kb/index.json` 與 `.kb/faiss_index/`;載入成功則不需再 `POST /index` 即可問答。

## 驗證方式

啟動伺服器前先設定 key:

```bash
export OPENAI_API_KEY="sk-..."
```

兩策略都用 OpenAI 產生最終回答;Vector RAG 另外在 `/index` 期間與每次查詢時使用 OpenAI embeddings。

```bash
# Health check
curl http://localhost:8000/health
# -> 200, {"status": "ok"}

# 尚未建立索引前進行聊天
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How long do refunds take?"}'
# -> 帶明確的 not_indexed 狀態(或 409)

# 從 docs/*.md 建立兩套索引
curl -X POST http://localhost:8000/index
# -> 200, {"files_indexed": N, "markdown_sections": M, "vector_chunks": K}

# 檢查策略 A 產生的 section index
cat .kb/index.json

# 檢查策略 B 持久化的 chunk metadata
cat .kb/faiss_index/metadata.json

# 重啟 server,不執行 POST /index 直接提問
# -> 啟動時應自動載入兩套索引

# 有根據的問題(其一)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How long do refunds take?"}'
# -> 200,至少 markdown 策略引用 refund_policy.md#refund-timeline

# 有根據的問題(其二)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Can I change my email address?"}'
# -> 200,至少 markdown 策略引用 account_help.md#change-email-address

# 超出知識庫範圍
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Which restaurants are nearby?"}'
# -> 200,兩策略都應回「無法確認」(這題同時用來校準 gate)
```

## 成本與比較定位

- 每次 `/chat` 會做**兩次** LLM 呼叫(再加 B 的一次 embedding),成本與延遲約為單策略的兩倍
- 本設計是「並排看行為差異」,**不是**「下 A 比 B 準」的 benchmark;要可重現的量化結論,需另跑固定題組與指標(見延伸目標的 Paraphrase Comparison)
- 最值得觀察的剛好是 OOS 與改寫題:A 常因詞彙無重疊而老實回無法確認,B 可能因語意沾邊而產生 false positive,反之亦然

## 技術棧

- **Backend:** FastAPI + uvicorn,提供 `/health`、`/index`、`/chat`(及延伸的 `/chat/stream`)。
- **Frontend:** 單一原生 HTML 頁面(HTML + vanilla JS,不上框架),樣式用 **Tailwind CSS**;呼叫 `/chat`,回答前先並排列出兩策略各自選中的 sources,再渲染答案。可由 FastAPI 的 `StaticFiles` 直接 serve,或交給 nginx。單頁建議用 Tailwind Play CDN(`<script src="https://cdn.tailwindcss.com">`),免 build step;若要正式 build(PostCSS / CLI、purge 未用 class)再另開前端建置流程即可。
- **容器化:** Docker Compose。

Challenge Track 的學生仍可使用任何語言或框架,以上為建議的預設組合。

**Docker Compose 結構建議**

FAISS 為 in-process、檔案式,OpenAI 是外部服務,因此不需要額外的 DB container——最小可行就是單一 `api` service:

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file: .env            # 內含 OPENAI_API_KEY
    volumes:
      - ./docs:/app/docs:ro   # 來源文件(唯讀)
      - ./.kb:/app/.kb        # 持久化索引(index.json / faiss_index)
```

重點:

- `./.kb` **必須**掛成 volume,索引才能跨 container 重啟存活——直接對應「重啟後不重建索引、直接提問」這個驗收。
- `docs/` 掛成唯讀;`OPENAI_API_KEY` 走 `.env`,不要寫進 image。
- 前端單一 HTML 由 `api` 一起 serve 即可;若想用 nginx 做 reverse proxy 或獨立 serve 靜態檔,再加一個 `web` service,但對這個規模非必要。

## 延伸目標

完成核心的 `/index` 與 `/chat` fan-out 流程後,可選一個或多個延伸目標。

### 分數門檻與 fallback

(本版已把基本 gate 提升為核心需求)可進一步調校 threshold 策略,讓弱結果誠實回無法確認,而非硬產生引用。

### Streaming 介面

新增 `POST /chat/stream`,以 SSE 逐 token 串流。注意 fan-out 下需處理兩條串流(可先回兩邊選中的 sources,再交錯或分段串流),並維持與 `/chat` 相同的 grounding 與引用規則。Optional UI:小型 HTML 頁面呼叫 `/chat/stream` 並逐步渲染。

### Browser UI

在 `/chat` 或 `/chat/stream` 上建立小型瀏覽器 UI,回答前先顯示兩策略各自選中的 sources,讓使用者檢查 grounding。

### 多格式匯入

索引前加一個 normalization pipeline:

```text
raw/*.txt or raw/*.html -> docs/*.md -> POST /index -> retrieval index
```

需求:以 Markdown 為標準格式、保留原始來源檔名、標題轉成 Markdown headings、匯入後重建索引。先從 `.txt` / `.html` 開始;PDF、試算表、逐字稿等作為 production extension 討論。

### 替代介面

```text
CLI:    kb index / kb ask
MCP:    expose index, search, chat as agent tools
Web UI: simple chat screen over /chat or /chat/stream
```

目標是比較介面的 trade-off,而非改變檢索設計。

### Wiki Index Generation

根據 `.kb/index.json` 產生 `wiki/index.md`,讓人類與 agent 瀏覽可用主題。

### Answer Filing

審核後將有用的 Q&A 寫回 `wiki/`,保留回到原始 Markdown section 的引用。

### Conversation Memory

加入簡短對話記憶以處理 follow-up;memory 可幫助理解 query,但最終回答仍須由檢索到的 sources 控制。

### Paraphrase Comparison

(與本版 fan-out 天然契合)建立改寫後的 queries,並排觀察 Markdown KB 與 Vector RAG 的 synonym misses、semantic false positives 與 citation quality。
