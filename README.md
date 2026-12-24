# agentic-credit-rag

An AI agent that answers questions about a real, heavily amended private credit agreement by deciding for itself what to search for, and citing the passages it read. It is for lenders and analysts who need to know what a loan says today.

> **Status:** in progress. The project skeleton, settings and checks are in place. The index, the search tool, the agent and the eval described below are **planned**.

## Why this exists

Private credit loans keep changing after they are signed. The Quantum Corp term loan used here was signed in August 2021 and amended sixteen times by June 2026. The question "what is the maturity date?" has a different answer depending on which filing you open, and some filings show deleted and inserted words side by side.

The usual way to answer questions from documents, retrieval-augmented generation (RAG), searches once and answers from whatever comes back. It has no way to notice that it found an old version and look again. This project gives the search to an AI agent instead: it can search, read, search again with better terms or in a specific amendment, and then answer. The planned eval scores it on 36 questions with known answers against [credit-agreement-rag](https://github.com/seanreed1111/credit-agreement-rag), a plain RAG system over the same filings, to measure whether the extra work is worth its cost.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Python | 3.13 (3.12+ supported), managed with uv 0.14.0 | Fast, locked, reproducible installs |
| Claude Agent SDK (`claude-agent-sdk`) | 0.2.204 | Will run the agent loop; bundles the Claude Code CLI, so no Node install |
| credit-agreement-rag | commit `0df65b9` | The plain-RAG baseline, and the source of the parser, chunker, embedder, vector store and eval questions |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Typed data models and all configuration |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint and format, type checks, tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One epic per build phase, so `bd ready` shows what's next |

## How it works

Planned design:

```mermaid
flowchart LR
  q([question]) --> agent{agent: what do I need next?}
  agent -->|search| tool[search_chunks]
  tool -->|chunks with ids| agent
  agent -->|enough evidence| check[check cited ids against what was read]
  check --> a([answer + citations])
  idx[(index of 19 filings)] --> tool
```

Every replaceable part sits behind a small `typing.Protocol`: `Retriever`, `DocumentCatalog`, `AgentRunner` and `ApiKeyProvider` here, plus the parser, embedder, vector store and judge protocols from credit-agreement-rag.

## Setup (WSL)

Run these in a WSL terminal, with the clone in your WSL home directory rather than under `/mnt/c`.

```bash
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh   # once, if uv is missing
git clone https://github.com/seanreed1111/agentic-credit-rag.git
cd agentic-credit-rag
uv sync
uv run acr --help
```

Issues are tracked with [beads](https://github.com/gastownhall/beads) 1.4.0. With `bd` installed, set up the clone once:

```bash
bd bootstrap                 # load the issues; `bd ready` then lists the next steps
bd hooks install --beads     # git hooks, including a gitleaks scan of every commit
```

### Configuration

Settings come from `ACR_*` environment variables or a `.env` file in the repo root (gitignored), and are read once at startup into one [`Settings`](src/agentic_credit_rag/settings.py) object.

## Testing and CI

```bash
uv run ruff check && uv run ruff format --check
uv run ty check
uv run pytest
```

The tests run offline. CI runs ruff, ty, pytest, gitleaks (full history) and zizmor on every pull request. Fake secrets in tests must contain `FAKEFAKEFAKE`; `.gitleaks.toml` allows only those.

## License

MIT, see [LICENSE](LICENSE). The SEC filings are public records and are not stored in this repo.
