# RAG Search Engine

A small movie search project with keyword (BM25), semantic, and hybrid search CLIs. Run commands from the repository root because the keyword index uses paths relative to the current directory.

## Requirements and setup

The project declares Python `>=3.14` and its dependencies in `pyproject.toml`. With [uv](https://docs.astral.sh/uv/), install them with:

```powershell
uv sync
```

Then run one of the CLI scripts with `uv run python ...`. The first semantic or hybrid run may download the Sentence Transformers model and create embedding caches. Hybrid search also needs the BM25 index files under `cashe\` (the directory is currently spelled `cashe` in the code).

## Hybrid search CLI

Run the help screen with:

```powershell
uv run python cli\hybrid_search_cli.py --help
```

The command shape is:

```text
uv run python cli\hybrid_search_cli.py COMMAND [ARGUMENTS]
```

### Weighted hybrid search

```powershell
uv run python cli\hybrid_search_cli.py hybrid_search "space adventure" 0.5
uv run python cli\hybrid_search_cli.py hybrid_search "space adventure" 0.7 10
```

Arguments are positional:

| Argument | Required | Meaning |
| --- | --- | --- |
| `query` | Yes | Search text. Quote it when it contains spaces. |
| `alpha` | Yes in practice | BM25 weight from `0` to `1`. Although the parser declares a default, it is positional and still required. |
| `limit` | No | Number of results; defaults to `5`. |

The score is `alpha × BM25 + (1 − alpha) × semantic`. `alpha=1` uses the keyword score and `alpha=0` uses the semantic score. Results show the title, combined score, both component scores, and a short description.

### Reciprocal Rank Fusion (RRF)

```powershell
uv run python cli\hybrid_search_cli.py rrf-search "space adventure"
uv run python cli\hybrid_search_cli.py rrf-search "space adventure" 60 10
```

Arguments are `query`, `k`, and optional `limit`. `k` defaults to `60` in the parser but is also positional and required in practice; `limit` defaults to `10`. RRF combines the keyword and semantic result ranks rather than their raw scores.

### Normalize a list of numbers

```powershell
uv run python cli\hybrid_search_cli.py normalize 2 4 8
```

This prints the input list and its min-max normalized values. If all values are equal, the result is a list of `1`s.

### Hybrid search notes

- On first use, hybrid search creates chunk embeddings in `cache\chunk_embeddings.npy` and `cache\chunk_metadata.json` when they are absent. It loads or builds the BM25 index under `cashe\`.
- The CLI currently has no `--alpha`, `--limit`, or `--k` flags; pass these as positional arguments in the order shown.
- RRF currently prints the first raw semantic and BM25 result records before its formatted results. It also builds the final list from the semantic result set, so a BM25-only match may not appear.
- Weighted search normalizes each result list before merging. If every score in a result list is identical, its current normalization helper can divide by zero; this is an implementation limitation rather than a CLI argument issue.

## Other available CLIs

### Keyword search

Run help:

```powershell
uv run python cli\keyword_search_cli.py --help
```

| Command | Usage | Purpose |
| --- | --- | --- |
| `search` | `search QUERY` | Return matching documents using indexed terms. |
| `build` | `build` | Build and save the inverted index. |
| `tf` | `tf TERM DOC_ID` | Term frequency for a term in a document. |
| `idf` | `idf TERM` | Inverse document frequency. |
| `tf-idf` | `tf-idf TERM DOC_ID` | TF-IDF score. |
| `bm25idf` | `bm25idf TERM` | BM25 inverse document frequency. |
| `bm25tf` | `bm25tf DOC_ID TERM [K1] [B]` | BM25 term-frequency component; defaults come from the implementation. |
| `bm25search` | `bm25search QUERY [LIMIT]` | BM25 search; limit defaults to `5`. |

Examples:

```powershell
uv run python cli\keyword_search_cli.py build
uv run python cli\keyword_search_cli.py bm25search "space adventure" 10
uv run python cli\keyword_search_cli.py bm25tf 123 adventure
```

The index is stored in `cashe\`. Run `build` before commands that load the index if those files do not exist.

### Semantic search

Run help:

```powershell
uv run python cli\semantic_search_cli.py --help
```

| Command | Usage | Purpose |
| --- | --- | --- |
| `verify` | `verify` | Load/create document embeddings and print their dimensions. |
| `embed` | `embed TEXT` | Generate and display a text embedding preview. |
| `embed-query` | `embed-query QUERY` | Generate and display a query embedding preview. |
| `search` | `search QUERY [LIMIT]` | Search using document embeddings. The parser currently declares `LIMIT` as a float, although result limits should be integers. |
| `chunk` | `chunk TEXT [CHUNK_SIZE] [OVERLAP]` | Print fixed-size word chunks; defaults are `200` and `20`. |
| `semantic-chunk` | `semantic-chunk TEXT [CHUNK_SIZE] [OVERLAP]` | Print sentence-based chunks; defaults are `200` and `20`. |
| `build-chunks` | `build-chunks` | Load or create chunk embeddings and metadata. |
| `semantic-search` | `semantic-search QUERY [LIMIT]` | Search over chunk embeddings; limit defaults to `5`. |

Examples:

```powershell
uv run python cli\semantic_search_cli.py verify
uv run python cli\semantic_search_cli.py semantic-search "a bear in London" 5
uv run python cli\semantic_search_cli.py chunk "First sentence. Second sentence." 200 20
```

## Command history and logging

The repository itself does not record past invocations. I checked the available PowerShell history for these CLI filenames. It contains setup/edit commands such as:

```powershell
ni cli\keyword_search_cli.py
ni cli\semantic_search_cli.py
ni cli\hybrid_search_cli.py
get-clipboard > .\cli\hybrid_search_cli.py
```

Those are commands related to creating or editing the CLI files; I did not find a saved `python ...cli...` search invocation in that history. The command tables above describe what the current source supports, not a complete history of commands you ran. PowerShell history may also omit runs started by an IDE or another tool/session.

To capture future PowerShell sessions, start a transcript before running commands:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path .\logs\cli-session.log -Append
uv run python cli\hybrid_search_cli.py hybrid_search "space adventure" 0.5 5
Stop-Transcript
```

The transcript records the interactive session and output. For a simple per-command output log, use PowerShell redirection:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
uv run python cli\hybrid_search_cli.py hybrid_search "space adventure" 0.5 5 *>> .\logs\hybrid-search.log
```

Redirection appends command output and errors, but does not itself provide a reliable audit trail of the exact command line. Keep the `logs\` directory out of version control if the logs may contain private queries; `.gitignore` currently does not ignore it.
