# Where the corpus manifest and eval questions come from

Both files are byte-for-byte copies from [credit-agreement-rag](https://github.com/seanreed1111/credit-agreement-rag), taken with `git show <commit>:<path>`. They are not in that package's wheel, so they are copied here. The commit is the same one `pyproject.toml` pins, and `tests/unit/test_copied_data.py` checks that the commit and both hashes still match.

- Repository: https://github.com/seanreed1111/credit-agreement-rag
- Commit: `0df65b905477fabc803207b38eea8bbde0b7d0e0`

| File here | Path there | sha256 |
|---|---|---|
| `corpus/documents.toml` | `corpus/documents.toml` | `02609b8b5dc3dc6fd7ef187b3591b28163c8a3ab5939501142c7e1c52023de50` |
| `evals/questions.jsonl` | `evals/questions.jsonl` | `6ba74bbd0dc009179749425264c3afc5a82ba951a1a81292e3fae5b2d0cb4ad0` |

`documents.toml` lists the 19 Quantum Corp term loan filings on SEC EDGAR. The filings are public records; they are downloaded, not stored in this repo. `questions.jsonl` holds the 36 eval questions with their gold answers.
