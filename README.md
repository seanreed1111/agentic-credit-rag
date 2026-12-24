# agentic-credit-rag

An AI agent that answers questions about a real, heavily amended private credit agreement by deciding for itself what to search for, and citing the passages it read. It is for lenders and analysts who need to know what a loan says today.

> **Status:** in progress. The first agent works from question to cited answer, with one tool: search. It has been tested against a scripted stand-in for Claude, not yet against the real model, so there are **no scores yet**. More tools, hybrid search, redline handling, self-checks and an API are **planned**.

## Why this exists

Private credit loans keep changing after they are signed. The Quantum Corp term loan used here was signed in August 2021 and amended sixteen times by June 2026. The question "what is the maturity date?" has a different answer depending on which filing you open, and some filings show deleted and inserted words side by side.

The usual way to answer questions from documents, retrieval-augmented generation (RAG), searches once and answers from whatever comes back. It has no way to notice that it found an old version and look again. This project gives the search to an AI agent instead: it can search, read, search again with better terms or in a specific amendment, and then answer. An eval scores it on 36 questions with known answers against [credit-agreement-rag](https://github.com/seanreed1111/credit-agreement-rag), a plain RAG system over the same filings, to measure whether the extra work is worth its cost.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Python | 3.13 (3.12+ supported), managed with uv 0.14.0 | Fast, locked, reproducible installs |
| Claude Agent SDK (`claude-agent-sdk`) | 0.2.204 | Runs the agent loop and serves its tools in-process; bundles the Claude Code CLI, so no Node install |
| Claude Opus 5.5 | `claude-opus-5-5` | Decides what to search for and writes the answer; same model as the baseline, so the comparison is about the design |
| credit-agreement-rag | commit `0df65b9` | The plain-RAG baseline, and the source of the parser, chunker, embedder, vector store and eval questions |
| fastembed + nomic-embed-text-v1.5 | 0.10.0 | Free local embeddings on a laptop CPU, no API key (through credit-agreement-rag) |
| httpx2 | 2.18.1 | Async download of the 19 filings from SEC EDGAR |
| anthropic | 2.25.0 | The eval's judge, a separate Claude call that grades answers |
| pydantic / pydantic-settings / pydantic-evals | 2.14.4 / 2.16.4 / 2.84.0 | Typed data models, all configuration, and the eval runner |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint and format, type checks, tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One epic per build phase, so `bd ready` shows what's next |

## How it works

```mermaid
flowchart LR
  edgar([SEC EDGAR]) -->|acr corpus fetch| raw[(19 filings)]
  raw -->|acr index| idx[(index)]
  q([question]) --> agent{agent: what do I need next?}
  agent -->|search_chunks| search[filter by filing or date, then top k]
  idx --> search
  search -->|chunks with ids| agent
  search -.->|every chunk returned| log[(evidence log)]
  agent -->|enough evidence| check[drop citations the agent never read]
  log --> check
  check --> a([answer + citations])
```

- **Index** (once, free): credit-agreement-rag's own parser, chunker and embedder turn each filing into overlapping 400-word chunks. The chunks and their ids are the same as the baseline's, so any later score difference comes from the agent.
- **Search:** `search_chunks` takes a query and optional filters: which filings, and dated after or before when. Filters apply before the top results are picked, so "search only the Sixteenth Amendment" is exact. With no filter it returns the baseline's own ranking.
- **Ask:** Claude decides what to search for, reads the results and searches again if it needs to. It has this one tool and nothing else: no shell, no files, no web. Each question has a limit on turns and on spend.
- **Check:** every chunk a search returns is written to an evidence log in this program, not by the model. A citation to anything outside that log is dropped and counted.
- **Eval:** the baseline's own judge and scorers grade the answers. A new scorer adds turns, tool calls, chunks read and cost. A question that hits a limit scores 0 and is reported.

Every replaceable part sits behind a small `typing.Protocol`: `Retriever`, `DocumentCatalog`, `AgentRunner` and `ApiKeyProvider` here, plus the parser, embedder, vector store and judge protocols from credit-agreement-rag.

## Setup (WSL)

Run these in a WSL terminal, with the clone in your WSL home directory rather than under `/mnt/c`.

```bash
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh   # once, if uv is missing
git clone https://github.com/seanreed1111/agentic-credit-rag.git
cd agentic-credit-rag
uv sync
```

### Get the filings and build the index

The filings are listed in [`corpus/documents.toml`](corpus/documents.toml) and downloaded, not stored here. SEC asks every client to identify itself, so put your contact details in a `.env` file in the repo root (gitignored). The API key is only needed to ask questions and run the full eval:

```bash
cat > .env <<'EOF'
ACR_EDGAR_USER_AGENT="agentic-credit-rag/0.1 Your Name you@example.com"
ANTHROPIC_API_KEY=your-key-here
EOF

uv run acr corpus fetch   # 19 filings into data/raw/, sha256s into corpus/manifest.lock.json
uv run acr index          # embeds on your CPU; the first run downloads the model, about 0.52 GB
```

sec.gov refuses many cloud machines, so run the download on your own.

## Usage

```bash
# free: no Claude calls
uv run acr eval --retrieval-only              # recall@8 on the 33 answerable questions

# billed to your Anthropic account
uv run acr ask "What is the current Maturity Date?"
uv run acr eval --ids Q23,Q29                 # a cheap subset
uv run acr eval                               # all 36 questions
```

`acr ask` prints the answer, where each citation comes from, and what the run took. `acr eval` writes `evals/results/<UTC time>-<commit>.json` and a `.md` summary with scores by answer type and difficulty.

**What it can cost:** each question stops once it has spent `ACR_MAX_BUDGET_USD`, $0.50 by default, so a full eval is capped at about $18 for the agent, plus the judge. The cap is checked after each model request, so a question can go over by the cost of its last request. No run has been measured yet.

**Baseline:** credit-agreement-rag has not published its baseline run yet. When it does, its results file goes in `evals/baseline/credit-agreement-rag-baseline-v1.json` and the summary shows both systems side by side. Until then that column reads n/a.

### Configuration

Settings come from `ACR_*` environment variables or a `.env` file in the repo root (gitignored), and are read once at startup into one [`Settings`](src/agentic_credit_rag/settings.py) object:

| Setting | Default | What it does |
|---|---|---|
| `ACR_EDGAR_USER_AGENT` | none | Contact details for SEC; needed only by `acr corpus fetch` |
| `ACR_DATA_DIR` | `data` | Where filings, the index and the embedding model are kept |
| `ACR_EMBEDDING_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | Changing it means re-running `acr index` |
| `ACR_CHUNK_WORDS` / `ACR_CHUNK_OVERLAP_WORDS` | `400` / `60` | Same: the saved index refuses to load when these differ |
| `ACR_TOP_K` | `8` | Chunks per search, unless the agent asks for another number |
| `ANTHROPIC_API_KEY` | none | Needed by `acr eval` for the judge. `acr ask` can use the bundled Claude Code CLI's own login instead |
| `ACR_MODEL` / `ACR_EFFORT` | `claude-opus-5-5` / `medium` | The agent; same as the baseline |
| `ACR_MAX_TURNS` / `ACR_MAX_BUDGET_USD` | `12` / `0.50` | Limits per question |
| `ACR_JUDGE_MODEL` / `ACR_JUDGE_EFFORT` | `claude-opus-5-5` / `low` | The judge; same as the baseline |
| `ACR_EVAL_MAX_CONCURRENCY` | `4` | Questions in flight during an eval |
| `ACR_PRICE_INPUT_PER_MTOK` / `ACR_PRICE_OUTPUT_PER_MTOK` | `4.0` / `20.0` | List prices used for the judge's cost line |
| `ACR_LOGS_PROMPTS` | `false` | Include question text in logs |
| `ACR_TESTS_USE_LIVE_API` | `false` | Run the test that calls Claude |

## Testing and CI

```bash
uv run ruff check && uv run ruff format --check
uv run ty check
uv run pytest

ACR_TESTS_USE_LIVE_API=true uv run pytest -m live   # billed: one real question on the real index
```

The normal tests run offline, on three invented filings and a stand-in embedder. Some use a scripted agent. Others start the real Agent SDK and its bundled CLI against a small stand-in for the Claude API on localhost, which proves the agent gets this repo's tool and no built-in ones, and that the turn and budget limits stop it. CI runs ruff, ty, pytest, gitleaks (full history) and zizmor on every pull request. Fake secrets in tests must contain `FAKEFAKEFAKE`; `.gitleaks.toml` allows only those.

Issues are tracked with [beads](https://github.com/gastownhall/beads) 1.4.0. With `bd` installed, set up the clone once:

```bash
bd bootstrap                 # load the issues; `bd ready` then lists the next steps
bd hooks install --beads     # git hooks, including a gitleaks scan of every commit
```

## License

MIT, see [LICENSE](LICENSE). The SEC filings are public records and are not stored in this repo.
