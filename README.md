# agentic-credit-rag

An AI agent that answers questions about a real, heavily amended private credit agreement by deciding for itself what to search for, and citing the passages it read. It is for lenders and analysts who need to know what a loan says today.

> **Status:** in progress. Downloading the filings, building the index, searching it and scoring that search all work. The agent, its answers and the full eval are **planned**.

## Why this exists

Private credit loans keep changing after they are signed. The Quantum Corp term loan used here was signed in August 2021 and amended sixteen times by June 2026. The question "what is the maturity date?" has a different answer depending on which filing you open, and some filings show deleted and inserted words side by side.

The usual way to answer questions from documents, retrieval-augmented generation (RAG), searches once and answers from whatever comes back. It has no way to notice that it found an old version and look again. This project gives the search to an AI agent instead: it can search, read, search again with better terms or in a specific amendment, and then answer. The planned eval scores it on 36 questions with known answers against [credit-agreement-rag](https://github.com/seanreed1111/credit-agreement-rag), a plain RAG system over the same filings, to measure whether the extra work is worth its cost.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Python | 3.13 (3.12+ supported), managed with uv 0.14.0 | Fast, locked, reproducible installs |
| Claude Agent SDK (`claude-agent-sdk`) | 0.2.204 | Will run the agent loop; bundles the Claude Code CLI, so no Node install |
| credit-agreement-rag | commit `0df65b9` | The plain-RAG baseline, and the source of the parser, chunker, embedder, vector store and eval questions |
| fastembed + nomic-embed-text-v1.5 | 0.10.0 | Free local embeddings on a laptop CPU, no API key (through credit-agreement-rag) |
| httpx2 | 2.18.1 | Async download of the 19 filings from SEC EDGAR |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Typed data models and all configuration |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint and format, type checks, tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One epic per build phase, so `bd ready` shows what's next |

## How it works

```mermaid
flowchart LR
  edgar([SEC EDGAR]) -->|acr corpus fetch| raw[(data/raw: 19 filings)]
  raw -->|acr index| idx[(data/index/plain)]
  idx --> search[search_chunks: filter by filing or date, then top k]
  search -->|acr eval --retrieval-only| recall([recall@8])
  q([question]) -.-> agent{agent, planned}
  agent -.->|search again?| search
  agent -.-> a([answer + citations, planned])
```

- **Index** (once, free): credit-agreement-rag's own parser, chunker and embedder turn each filing into overlapping 400-word chunks. The chunks and their ids are the same as the baseline's, so any later score difference comes from the agent.
- **Search:** `search_chunks` takes a query and optional filters: which filings, and dated after or before when. Filters apply before the top results are picked, so "search only the Sixteenth Amendment" is exact. With no filter it returns the baseline's own ranking.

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

The filings are listed in [`corpus/documents.toml`](corpus/documents.toml) and downloaded, not stored here. SEC asks every client to identify itself, so put your contact details in a `.env` file in the repo root (gitignored):

```bash
cat > .env <<'EOF'
ACR_EDGAR_USER_AGENT="agentic-credit-rag/0.1 Your Name you@example.com"
EOF

uv run acr corpus fetch   # 19 filings into data/raw/, sha256s into corpus/manifest.lock.json
uv run acr index          # embeds on your CPU; the first run downloads the model, about 0.52 GB
```

sec.gov refuses many cloud machines, so run the download on your own.

## Usage

```bash
uv run acr eval --retrieval-only              # recall@8 on the 33 answerable questions; free
uv run acr eval --retrieval-only --ids Q02,Q23
```

This runs one search per question and checks whether the passage that holds the answer is in the top 8. It calls no paid API and gives the same result every time.

### Configuration

Settings come from `ACR_*` environment variables or a `.env` file in the repo root (gitignored), and are read once at startup into one [`Settings`](src/agentic_credit_rag/settings.py) object. The ones in use so far:

| Setting | Default | What it does |
|---|---|---|
| `ACR_EDGAR_USER_AGENT` | none | Contact details for SEC; needed only by `acr corpus fetch` |
| `ACR_DATA_DIR` | `data` | Where filings, the index and the embedding model are kept |
| `ACR_EMBEDDING_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | Changing it means re-running `acr index` |
| `ACR_CHUNK_WORDS` / `ACR_CHUNK_OVERLAP_WORDS` | `400` / `60` | Same: the saved index refuses to load when these differ |
| `ACR_TOP_K` | `8` | Chunks per search |

## Testing and CI

```bash
uv run ruff check && uv run ruff format --check
uv run ty check
uv run pytest
```

The tests run offline, on three invented filings and a stand-in embedder. CI runs ruff, ty, pytest, gitleaks (full history) and zizmor on every pull request. Fake secrets in tests must contain `FAKEFAKEFAKE`; `.gitleaks.toml` allows only those.

Issues are tracked with [beads](https://github.com/gastownhall/beads) 1.4.0. With `bd` installed, set up the clone once:

```bash
bd bootstrap                 # load the issues; `bd ready` then lists the next steps
bd hooks install --beads     # git hooks, including a gitleaks scan of every commit
```

## License

MIT, see [LICENSE](LICENSE). The SEC filings are public records and are not stored in this repo.
