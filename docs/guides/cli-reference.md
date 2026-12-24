# Arc CLI Reference

The `arc` command-line tool provides all operations for semantic and full-text search with Qdrant, and optionally MeiliSearch.

The CLI can describe its complete, installed command tree without consulting
this document:

```bash
arc --help-all          # Help text for every command and option
arc --json --help-all   # Machine-readable command manifest for agents and tools
```

Both forms are generated from the live Click command tree, so they reflect the
version of `arc` that is actually installed.

## Installation & Setup

### Development Mode

```bash
# From repository root
bin/arc <command> [options]
```

### Installed Mode

```bash
# After pip install -e .
arc <command> [options]
```

## Command Overview

### Which Commands to Use

**For general use, always prefer `arc corpus` commands.** They manage a
corpus's Qdrant collection, and the MeiliSearch index of a `meili` corpus,
together, which is the intended workflow for almost all cases.

- **Use Corpus** (`arc corpus ...`): Both semantic (conceptual) and full-text
  (exact phrase) search. Recommended for all new work.
- **Use Collection** (`arc collection ...` / `arc index ...`): Qdrant-only,
  semantic search only. Advanced — use only if you explicitly don't want
  full-text search.
- **Use Indexes** (`arc indexes ...`): MeiliSearch-only, full-text search only.
  Advanced, and needs the optional MeiliSearch backend
  (`meilisearch.enabled: true`).

### Corpus Management (Recommended)

A "corpus" is a Qdrant collection that serves both semantic and full-text
search. Its full-text search comes from a text index in that collection (the
`qdrant` text backend, the default for a new install), or from a MeiliSearch
index of the same name when the corpus's `text_backend` is `meili`. See
[Optional MeiliSearch](#optional-meilisearch), and
[Moving to Qdrant-only text search](qdrant-only-text.md) to move a `meili`
corpus.

```bash
arc corpus create <name> --type <type>        # Create the corpus
arc corpus list                               # List corpora with cached item counts and descriptions
arc corpus list --details                     # Add model, last sync, chunk counts, and exact item counts
arc corpus update <name>                      # Update description metadata
arc corpus sync <name> <path> [<path>...]     # Index files into the corpus
arc corpus repair <name>                      # Repair verifier-selected unhealthy files
arc corpus migrate-text <name> --to qdrant|meili  # Move text search between backends
arc corpus items <name>                       # List items (parity status on a meili corpus)
arc corpus verify <name>                      # Verify corpus health
arc corpus doctor [<name>...]                 # Check all corpora; list fix commands
arc corpus jobs                               # List running syncs/drains and queued hook work
arc corpus parity <name>                      # Check/restore parity (meili corpora; qdrant: text index coverage)
arc corpus delete <name>                      # Delete the collection and any MeiliSearch index
```

### Search Commands

```bash
arc search semantic <query> --corpus <name>                 # Semantic search (Qdrant)
arc search semantic <query> --corpus <n1> --corpus <n2>     # Multi-corpus search
arc search text <query> --corpus <name>                     # Full-text search (Qdrant text index; MeiliSearch on a meili corpus)
arc search passage <chunk-id> --corpus <name>               # Text around a hit
```

**IMPORTANT:** The subcommand (`semantic` or `text`) must come *before* the query.

**Options common to `semantic` and `text`:**

- `--corpus`: Corpus to search. Repeat the flag to search multiple corpora.
- `--filter`: Metadata filter, with the same syntax in both modes (see
  [Search Filters](#search-filters))
- `--limit`: Number of results to return
- `--offset`: Number of results to skip (for pagination)
- `--verbose`, `-v`: Verbose output
- `--json`: Output JSON format (alias for `--format json`)
- `--format text|compact|json`: Output format; defaults to the existing terminal text
- `--max-content-chars N`: Maximum source characters per hit, in any format.
  `0` means unlimited; negative values are rejected. Overrides the format's
  default content limit, independently of `--verbose`.

For agents and shell pipelines, use compact output without a JSON wrapper:

```bash
arc search semantic "authentication" --corpus Code --limit 5 \
  --format compact --max-content-chars 1200
arc search text "authenticate" --corpus Code --format compact
arc search semantic "authentication" --corpus Code --json --max-content-chars 0
```

Compact output includes the query, corpora, returned count, and each hit's
numbered cite (such as `DevRef:Database-Books/db(31).pdf#page=89`) with its
score. It preserves content indentation and long lines without terminal
styling or wrapping. Numbering respects `--offset`. The default is 500 source
characters per hit, including with `--verbose`; shortened content is followed
by a separate `[truncated]` line outside that character budget. Empty searches
print a header with `returned: 0`. Diagnostics go to stderr and failures exit
nonzero, so no stderr suppression is needed.

Terminal text output also prints each hit's cite. Without an explicit content
limit it keeps its usual snippet and line limits; with one it shows raw content
up to the limit.

Both modes emit the same JSON: the `{status, message, data, errors}` envelope,
with `data.hits` holding `corpus`, `chunk_id`, `locator`, `cite`, `score`,
`snippet` and `snippet_truncated`. The snippet is bounded to 500 characters
unless `--max-content-chars` says otherwise, and `--verbose` adds each hit's
stored `metadata`. A cite is `<corpus>:<path>[#page=N|#L<a>-<b>|#<heading>]`,
with the path relative to a sync root that `arc corpus sync` records, or
absolute (home as `~`) until one is recorded.
[CLI Output Format](../reference/cli-output-format.md) gives the full schema
and cite grammar. `--json` cannot be combined with `--format text` or
`--format compact`.

**`arc search semantic` only:**

- `--vector-name`: Vector name to use (auto-detected if not specified). Needed
  only for multi-vector collections where the default cannot be inferred.
- `--score-threshold`: Minimum similarity score; results below it are dropped.
  Useful to cut weak matches when a query has few good hits.
- `--include-references`: Include PDF reference-section chunks. References are
  excluded from semantic search by default.
- `--offline`: Use only embedding models already in the local cache. A model
  that is missing or incomplete fails `semantic-unavailable` instead of
  downloading on first use.
- `--collection`: *(Deprecated)* Collection to search — use `--corpus`.

**`arc search text` only:**

- `--index`: *(Deprecated)* MeiliSearch index to search — use `--corpus`.

```bash
# Drop weak matches and pin an explicit vector
arc search semantic "query" --corpus MyCorpus --score-threshold 0.5
arc search semantic "query" --corpus MyCorpus --vector-name dense
```

**`arc search passage`** reads the text around a hit without a second search.
Pass the hit's `chunk_id` (shown with `--json`) and its corpus:

```bash
arc search passage 0b6f2c1e-6f1a-4d55-9a57-3c1c3f9b1a21 --corpus DevRef
arc search passage 0b6f2c1e-6f1a-4d55-9a57-3c1c3f9b1a21 --corpus DevRef --after 3 --json
```

- `--corpus`: The corpus that holds the chunk (required).
- `--before N`, `--after N`: Neighbouring chunks to include on each side of the
  hit's chunk, 0 to 5 (default 1). Neighbours come from the same file and
  version, in order, with chunk overlap removed.
- `--max-chars N`: Maximum characters of passage text; `0` (the default) is
  unlimited. Shortened text is marked `[truncated]`, or `truncated: true` in
  JSON.
- `--json`: Output JSON format.

Terminal output prints the hit's cite, the window's chunk range, its first and
last chunk ids (to page further), and then the text. An unknown id, or one a
resync replaced, fails `unknown-chunk` (exit 3); search again for a current id.
[CLI Output Format](../reference/cli-output-format.md#search-passage---json)
gives the JSON schema.

### Search Filters

`--filter` is parsed once and translated for each backend, so a filter means the
same thing in `arc search semantic` and `arc search text`:

| Form | Example | Meaning |
| --- | --- | --- |
| `key=value` | `filename=db(31).pdf` | Exact match; whitespace around `=` is trimmed |
| `key op value` | `page_number >= 39` | `>`, `>=`, `<` or `<=` against a number |
| `key:op:value` | `page_number:gte:80` | `match`, `in`, `gte`, `gt`, `lte`, `lt` or `contains` |
| `in` values | `language:in:python\|java` | Any of the `\|`-separated values |
| JSON | `{"filename": "db(31).pdf"}` | Exact match; a list value means `in` |

Join terms with `,` or an upper-case `AND`; every term must match. Range values
must be numbers. Quote a value, single or double, when it holds a `,` or an
upper-case keyword such as `AND` or `OR`; inside quotes `\"`, `\'` and `\\`
escape. A quote opens a value only where one starts, so `author=O'Brien` needs
none. For a MeiliSearch corpus every value is sent quoted, so `(`, spaces and
quotes in a value survive. `contains` works in semantic search and in text
search on Qdrant corpora, not on MeiliSearch corpora, because MeiliSearch's
`CONTAINS` is experimental.

```bash
arc search text "transaction" --corpus DevRef --filter "filename=db(31).pdf,page_number:gte:80"
arc search text "transaction" --corpus DevRef --filter 'filename="a, b.pdf" AND page_number >= 39'
arc search semantic "transaction isolation" --corpus DevRef --filter '{"filename": "db(31).pdf"}'
```

A string that uses MeiliSearch syntax the forms above lack, outside quoted
values, is read as a native MeiliSearch expression: an upper-case `OR`, `NOT`,
`TO`, `IN`, `EXISTS`, `IS NULL` or `IS EMPTY`, the operator `!=`, or a
parenthesized group where a term begins (`(a=1 OR b=2)`, `a=1 AND (b=2 OR c=3)`).
A `(` inside a value, as in `db(31).pdf`, stays part of the value.

A filter fails with `bad-filter` (exit code 2) when a term does not parse, when
it names a field the corpus cannot filter on (the error lists the fields it
can), or when it uses the other mode's native syntax. Text search checks fields
against the MeiliSearch index's filterable attributes. Semantic search checks
them against the same list for the corpus type, under the Qdrant payload names:
in code corpora `language`, `project` and `branch` are `programming_language`,
`git_project_name` and `git_branch`.

**Advanced: native syntax.** Each backend's own syntax passes through only where
that backend serves the search. Text search on a MeiliSearch corpus takes
MeiliSearch expressions, which add `OR`, `NOT`, `!=`, `IN`, `TO`, `EXISTS`,
`IS NULL`, `IS EMPTY` and grouping; semantic search and text search on a Qdrant
corpus refuse them with `bad-filter`:

```bash
arc search text "query" --corpus DevRef --filter 'filename = "a.pdf" OR filename != "b.pdf"'
```

Semantic search and text search on a Qdrant corpus take Qdrant filter JSON with a
top-level `must`, `should` or `must_not`, unchecked against the field list; text
search on a MeiliSearch corpus refuses it:

```bash
arc search semantic "query" --corpus DevRef \
  --filter '{"must": [{"key": "chunk_index", "match": {"value": 3}}]}'
```

### Log Commands

```bash
arc log tail               # Tail the current interaction log
arc log tail --lines 50    # Print recent log lines, then follow new entries
```

### Diagnostics, Models & Store

```bash
arc doctor                                 # Verify setup and prerequisites
arc models list                            # List available embedding models
arc models workers                         # Show remote embedding workers
arc models deploy                          # Install or update remote embedding workers
arc models stop                            # Stop remote embedding workers
arc models start                           # Start stopped remote embedding workers
arc models wake                            # Wake sleeping workers (Wake-on-LAN)
arc models serve                           # Run an embedding worker (on a worker host)
arc mcp                                    # Serve read-only arc tools to an MCP client
arc store <file> --collection <name>       # Store agent content for long-term memory
```

### Collection Management (Qdrant Only)

Use collections when you only need semantic search:

```bash
arc collection create <name> --type <type>    # Create Qdrant collection
arc collection list                           # List all collections
arc collection info <name>                    # Show collection details
arc collection items <name>                   # List indexed files/repos
arc collection verify <name>                  # Verify collection integrity
arc collection export <name> -o <file>        # Export to portable format
arc collection import <file>                  # Import from export file
arc collection delete <name>                  # Delete collection
```

### Index Management (MeiliSearch Only)

Use indexes when you only need full-text search:

```bash
arc indexes create <name> --type <type>              # Create MeiliSearch index
arc indexes list                                     # List all indexes
arc indexes items <name>                             # List indexed documents
arc indexes info <name>                              # Show index details
arc indexes verify <name>                            # Verify index health
arc indexes export <name> -o <file>                  # Export documents to JSONL
arc indexes import <file> --into <name>              # Import documents from JSONL
arc indexes list-projects <name>                     # List git projects in an index
arc indexes delete-project <project> --index <name>  # Delete one git project/branch
arc indexes delete <name>                            # Delete index
arc indexes update-settings <name> --type <type>    # Update index settings
```

### Indexing Commands (Single-System, Advanced)

For direct indexing to a single system. **Prefer `arc corpus sync` for normal
use** — these commands exist for workflows that deliberately need only one
system.

```bash
arc index pdf <path> --collection <name>      # Index PDFs to Qdrant (semantic)
arc index code <path> --collection <name>     # Index source code to Qdrant
arc index markdown <path> --collection <name> # Index Markdown to Qdrant
arc index text pdf <path> --index <name>      # Index PDFs to MeiliSearch (full-text)
arc index text code <path> --index <name>     # Index code to MeiliSearch
arc index text markdown <path> --index <name> # Index Markdown to MeiliSearch
```

### Corpus Commands (Detailed)

A "corpus" is a Qdrant collection whose full-text search is served by its text
index (`qdrant`, the default) or by a MeiliSearch index of the same name
(`meili`); see [Corpus Management](#corpus-management-recommended).

```bash
arc corpus create <name> --type <type> --models <model>  # Create the corpus
arc corpus create <name> --type <type> --text-backend qdrant  # Text search from the collection, no MeiliSearch
arc corpus create <name> --type <type> --text-backend meili   # Text search from a MeiliSearch index
arc corpus update <name> --description <text>            # Update metadata
arc corpus update <name> --clear-description             # Remove the corpus description
arc corpus delete <name>                                 # Delete the collection and any MeiliSearch index
arc corpus sync <name> <path> [<path>...]                # Index files (multiple paths supported)
arc corpus repair <name>                                 # Repair verifier-selected unhealthy files
arc corpus migrate-text <name> --to qdrant|meili     # Move text search between backends
arc corpus info <name>                                   # Show corpus details
arc corpus items <name>                                  # List indexed items (parity status on a meili corpus)
arc corpus verify <name>                                 # Verify corpus health
arc corpus doctor [<name>...]                            # Check all corpora, list commands to fix them
arc corpus parity <name>                                 # Restore parity between indexes (meili corpora)
arc corpus hook install <name>                           # Auto-sync a git repo's branch
```

Without `--text-backend`, `corpus create` uses `corpus.default_text_backend`
from `~/.config/arcaneum/config.yaml` (see [Optional MeiliSearch](#optional-meilisearch)).
`--text-backend meili` is refused while `meilisearch.enabled` is `false`.

**Note:** If you already have a collection and index with the same name, you can
use `corpus sync` directly - no need to run `corpus create` first.

### Corpus Sync Options

```bash
arc corpus sync MyCorpus /path/to/files                    # Basic sync (file-level change detection)
arc corpus sync MyCorpus /path/one /path/two               # Multiple paths
arc corpus sync MyCorpus /path --parity                    # Detect renames, remove files no longer on disk
arc corpus sync MyCorpus /path --parity --dry-run          # Preview rename/remove changes
arc corpus sync MyCorpus /path --force                     # Force reindex all
arc corpus sync MyCorpus /path --include-stale-policy      # Migrate unchanged stale-policy files
arc corpus sync MyCorpus /path --verify                    # Verify after sync
arc corpus sync MyCorpus /path --gpu                       # Opt into accelerator embedding
arc corpus sync MyCorpus /path --models arctic-m           # Use specific model
arc corpus sync MyCorpus /path --max-embedding-batch 8     # Limit batch size (OOM recovery)
arc corpus sync MyCorpus /path --verbose                   # Detailed progress
arc corpus sync MyCorpus --from-file paths.txt             # Read paths from file (or "-" for stdin)
arc corpus sync MyCorpus --from-index method=pymupdf_normalized --dry-run  # Preview re-extraction by stored metadata
arc corpus sync MyCorpus --from-index method=pymupdf_normalized            # Re-extract the selected files
```

**Selecting files by stored metadata:**

`--from-index` takes comma-separated terms that must all match. Shorthand keys
name the fields worth re-indexing by:

| Key | Stored field | Matches |
| --- | --- | --- |
| `method` | `quality_manifest.extraction_method` | Any part of a combined method, so `method=pymupdf_normalized` also selects `pymupdf4llm_markdown+pymupdf_normalized` |
| `fallback` | `quality_manifest.fallback_reason` | Why the preferred extractor was skipped: `LayoutConversionError`, `LayoutWorkerTimeout`, `LayoutWorkerCrashed`, `dropout_recovered` |
| `ocr` | `quality_manifest.ocr.reason` | Why OCR ran: `garbled`, `quality`, `empty`, `forced` |
| `warning` | `quality_manifest.quality_warnings` | A recorded warning, e.g. `low_text_pages`, `empty_pages` |
| `version` | `app_version` | The arc version that indexed the file; supports `=`, `<`, `<=`, `>`, `>=` |

Any other key is read as a dotted payload path, for example
`quality_manifest.page_coverage.page_count=3`. Matching is case-insensitive.
`!key` (no value) selects files whose record does not store that field at all,
as in Kubernetes label selectors; quote the selector so the shell leaves `!`
alone.
A key that no indexed chunk records is an error rather than an empty
selection: it is either a typo or a field this corpus type (or the arc version
that indexed it) does not store. `fallback` is recorded only by files indexed
after it was introduced.

```bash
arc corpus sync Papers --from-index method=pymupdf_normalized
arc corpus sync Papers --from-index fallback=LayoutWorkerTimeout --dry-run
arc corpus sync Notes --from-index 'version<0.10.0'
arc corpus sync Papers --from-index 'method=pymupdf_normalized,version<0.10.0'
arc corpus sync Papers --from-index 'method=pymupdf_normalized,!fallback'  # What doctor suggests
```

**Git-Aware Sync Options (for code corpora):**

```bash
arc corpus sync MyCorpus /path/to/repo --git-update        # Skip repos whose HEAD commit is unchanged
arc corpus sync MyCorpus /path/to/repo --git-version       # Keep multiple versions indexed
```

**Options:**

- `--parity`: Detect renamed/moved files by content hash and **remove indexed
  entries for files that no longer exist on disk** (scoped to the directories
  being synced). On a `meili` corpus it also checks cross-system parity
  between Qdrant and MeiliSearch and backfills what one side lacks. On a
  `qdrant` corpus there is no second store: Qdrant's paths are every indexed
  path, no backfill is planned (the summary's `meili_*` counts are 0), and
  renames and removals apply through Qdrant alone.
  For PDF corpora, byte-identical paths are tracked as aliases of one
  deterministic canonical document. Removing or renaming an alias preserves
  the shared chunks; removing the canonical path promotes the
  lexicographically first live alias after read-back (Qdrant's, plus
  MeiliSearch's on a `meili` corpus).
  Slower — scrolls the full index. For standalone cross-system repair without
  indexing a directory, use [`arc corpus parity`](#corpus-parity) instead.
- `--dry-run`: Show what would be synced, renamed, or removed without making
  changes. Pairs well with `--parity` to preview cleanup.
- `--force`: Force reindex all files (replaces existing chunks once the new ones
  are embedded, so a failed or interrupted file keeps its old chunks)
- `--include-stale-policy`: Re-index otherwise unchanged files whose indexing
  policy is stale or missing. Ordinary sync reports and skips these files so a
  legacy corpus is never migrated implicitly.
- `--verify`: Verify collection integrity after indexing
- `--gpu`: Opt into accelerator embedding. CPU is the stable default.
- `--cpu-workers`: Batch parallelization workers for CPU mode (default: 1)
- `--models`: Embedding models to use (comma-separated; default comes from corpus metadata)
- `--file-types`: Comma-separated extensions to index (e.g., `.py,.md`)
- `--from-file`: Read paths from a file (one per line), or `-` for stdin
- `--from-index SELECTOR`: Re-index the already-indexed files whose stored
  metadata matches SELECTOR. Use it when extraction improves but the source
  files have not changed, so ordinary change detection would skip them. The
  selected files are always re-extracted (no `--force` needed); files gone from
  disk are reported and skipped, never deleted. Cannot be combined with PATH,
  `--from-file`, `--changed-since`, `--drain-spool`, or `--parity`. See
  "Selecting files by stored metadata" above for the selector syntax.
- `--max-embedding-batch`: Cap embedding batch size (use 8-16 for OOM recovery)
- `--remote-embed`: Also send `on-request` models (by default `qwen3-embed`) to
  the configured remote embedding workers for this run. See
  [Remote Embedding Workers](#remote-embedding-workers).
- `--local-embed`: Embed every model locally for this run, ignoring configured
  remote workers
- `--no-auto-deploy`: Report remote workers running other code instead of
  updating them with a background `arc models deploy` for this run (as
  `remote_embedding.auto_deploy: false`). See
  [Remote Embedding Workers](#remote-embedding-workers).
- `--background`: Run below interactive work such as compilers and tests, for
  continuous indexing on a busy machine. On macOS, arc and its worker processes
  run at nice 10: CPU priority only, so disk I/O and swap page-ins are not
  throttled. On Linux, arc runs at `SCHED_IDLE`, nice 19. Docker is unchanged
  on both, so searches are unaffected. Nothing is restored on exit: raising a
  priority again needs root.
- `--text-workers`: Parallel workers for code AST chunking (default: auto)
- `--order`: Order files are indexed in: `path` (default, alphabetical), `newest`
  (most recently modified first), or `oldest`. Affects processing order only, not
  what gets indexed or how results rank.
- `--skip-dir-prefix`: Skip directories starting with PREFIX (default: `_`, repeatable)
- `--no-skip-dir-prefix`: Disable all directory prefix skipping
- `--timeout`: Qdrant timeout in seconds (default: 120, increase for very large files)
- `--changed-since REV`: Sync only the files a git commit or range touched, and
  remove the ones it deleted. Asks git instead of walking the tree, so it stays
  cheap on large repos. Accepts a commit (`HEAD`) or a range
  (`ORIG_HEAD..HEAD`); defaults to the current directory's repo when no PATH is
  given. Mutually exclusive with `--from-file`.
- `--drain-spool`: Index every path the git hook queued for this corpus, looping
  until the spool is empty. This is what `arc corpus hook` runs in the
  background; a burst of commits coalesces into one embedding-model load.
  Single-flight per corpus — a second worker exits rather than racing.
- `--max-batches N`: With `--drain-spool`, stop after N batches (default:
  unlimited). Leftover work stays spooled for the next run.
- `--no-wait`: Fail immediately if another sync of this corpus is already running,
  instead of queueing behind it. Syncs of one corpus are serialized by a per-corpus
  write lock so concurrent runs cannot duplicate entries or drift the two indexes
  apart; different corpora never block each other, and `--dry-run` takes no lock.
- `--lock-timeout`: Seconds to wait for the corpus write lock before giving up
  (default: 600)
- `--verbose`: Show detailed progress (files, chunks, indexing)
- `--json`: Output JSON format for scripting
- `--git-update`: Commit-hash fast path; skip an entire git repo when its HEAD commit
  matches the last indexed commit
- `--git-version`: Keep multiple versions indexed (different commits coexist)
- `--mem-probe-interval`: Seconds between background memory snapshots (default: 0=off).
  Survives encode hangs that the per-file probe can't observe.
- `--mem-probe-log`: JSONL output path for memory snapshots (default:
  `~/.arcaneum/logs/arc-mem-<utc>-<pid>.jsonl`; pass `-` for stderr).

Markdown corpora discover `.md`, `.markdown`, `.mdown`, and zstd-compressed
`.md.zst` variants by default. Compressed files follow the same frontmatter,
chunking, hashing, and incremental-sync path as plain Markdown.

**Git Sync Modes:**

| Mode            | Behavior                                                                             | Use Case                                 |
| --------------- | ------------------------------------------------------------------------------------ | ---------------------------------------- |
| Default         | Discover git repos with `git ls-files`; check changed files by path, mtime, and size | General use, local worktrees             |
| `--git-update`  | Before file checks, skip whole repos whose HEAD commit is unchanged                  | CI/batch re-indexing committed snapshots |
| `--git-version` | Index each commit as separate version                                                | Compare code across versions             |

**Note:** Default code sync is already git-aware. `--git-update` is not needed to
recognize repos; it is an opt-in commit-hash skip and can skip uncommitted
working-tree changes when HEAD has not changed. `--git-update` and `--git-version`
are mutually exclusive. Use `--force` to override either mode.

### Corpus Hook

Keep a corpus in sync with a working repo automatically. Without a hook, an
indexed repo drifts behind its source tree between manual syncs.

```bash
arc corpus hook install                               # guided: pick/create a corpus, choose hooks
arc corpus hook install MyCorpus                      # follow the default branch of this repo
arc corpus hook install MyCorpus --branch develop     # follow another branch
arc corpus hook install MyCorpus --service            # plus an OS watcher (see below)
arc corpus hook status                                # what is installed here
arc corpus hook uninstall MyCorpus                    # remove just this corpus's block
```

**How it works:**

Each corpus follows one branch of the repo: the remote's default branch
(`origin/HEAD`), else the branch checked out at install time, or whatever
`--branch` names. Commits on other branches, including those made in linked
worktrees, are never indexed.

The hook records the last commit of that branch it queued (the mark, under
`~/.local/share/arcaneum/hook-marks/`). Every installed hook point runs the
same check: when the repo has the branch checked out and its tip differs from
the mark, it asks git which paths differ between the two (`git diff-tree`, not
a tree walk), writes them to a spool directory, advances the mark, and starts a
detached worker that runs `arc corpus sync <name> --drain-spool`. Because the
check compares where the branch is with where it was, every way the branch
moves looks the same: commit, merge (including a conflicted one), pull, rebase,
amend, reset, or a tool writing it with `commit-tree` and `update-ref`. If an
event is missed, the next one catches up from the mark.

Indexing reads the working tree, so a branch that moves while another is
checked out (`git branch -f`, a fetch into it) is caught up when it is checked
out again. Queued entries are pinned to the branch the same way: the worker
leaves them in the spool while the repo has another branch checked out, and
keeps a batch for retry if the branch changed while it was indexing. The worker holds a per-corpus lock and
drains until the spool is empty, so a burst of commits pays one embedding-model
cold start instead of one per commit. Deleted and renamed-away paths are removed
from Qdrant, and from MeiliSearch for a `meili` corpus.

Every drain, whether the hook or the `--service` watcher starts it, runs with
`--background`, so indexing stays below compilers and tests on the same
machine, and so does the backfill the guided install offers. Hooks installed
before branch pinning queue whatever each commit touched on any branch; rerun
`arc corpus hook install` to update them.

The hook never blocks or fails a git operation: it runs detached, swallows
errors, and exits 0 on every path.

**Spawn gating:** the hook starts a worker only when this repo has queued
entries; most invocations find the mark current and stop after two `git`
calls. Before starting a worker the hook also checks whether one already
holds the drain lock, and skips the spawn entirely when so — the
paths are spooled either way, so the running worker picks them up on its next
loop. Otherwise it waits briefly (`ARC_HOOK_DEBOUNCE`, default 3s) so a burst
coalesces into one worker. Measured on a real rebase before this gating: 1299
spawns died on the lock against 51 useful batches, each costing ~1s of
interpreter startup alongside the worker actually indexing.

The check itself has to stay far cheaper than the spawn it prevents, so it
never invokes `arc`: it uses `flock(1)` where that exists, and otherwise a small
standalone script (`~/.local/share/arcaneum/hook-probe-lock.py`, written at
install time and run with `$ARC_HOOK_PYTHON` or `python3`) that holds only
`fcntl`. Measured at ~21ms against the ~1.1s spawn.

**Seeing workers in `ps`/`top`:** background drains otherwise appear as the
interpreter and script paths, which is unreadable when a commit burst spawns
several at once. Install the optional extra to have them show what they are
doing instead:

```bash
pip install 'arcaneum[proctitle]'
```

Processes then read `arc corpus sync MyCorpus --drain-spool --background`, and a running
drain reports its progress as `arc drain MyCorpus (batch 2, 18 files)`. Without
the extra, everything behaves exactly as before.

**Logging:** `~/.local/state/arcaneum/hook.log` records what the hook queued and
one line per drained batch, including failures — a failed batch and a successful
one both leave an empty spool, so the log is the only way to tell them apart
after the fact. Under `--service`, launchd and systemd are configured to append
the worker's output to the same file.

**Guided install:**

Run `arc corpus hook install` with no corpus name to be walked through it. It
lists existing corpora and lets you pick one — or create one, inferring the type
from what the repo actually contains (mostly `.py`/`.ts` → `code`, mostly `.md`
→ `markdown`, mostly `.pdf` → `pdf`). It then suggests the default hook points
and offers the initial backfill, which runs with `--background`. The backfill
is offered only while the followed branch is checked out, since it reads the
working tree.

The corpus picker has no default on purpose: wiring a repo into the wrong corpus
is not something that should happen by pressing Enter.

**Install options:**

- `--repo PATH`: Repository to install into (default: current directory)
- `--branch NAME`: Branch to follow (default: the remote's default branch,
  else the current one). Reinstalling with another branch moves every hook
  point for the corpus in that repo to it.
- `--hook NAME`: Hook point to install; repeatable. The default is
  `reference-transaction`, `post-checkout` and `post-rewrite`.
  `reference-transaction` (git 2.28+) is the only hook git runs for every ref
  update, plumbing and resets included; the other two cover the moments HEAD
  re-attaches to the branch, which older git may not report through it. With
  git older than 2.28 the default is `post-commit`, `post-merge`,
  `post-checkout` and `post-rewrite`, and branch moves made by plumbing or
  `reset` wait for the next of those to fire. Each hook point runs the same
  check, so installing more than needed costs only a few milliseconds.
- `--no-spawn`: Queue touched paths but start no worker. Drain on your own
  schedule with `arc corpus sync <name> --drain-spool`, or use `--service`.
- `--yes` / `-y`: Take the defaults instead of prompting, for scripts and
  agents. Requires at least one corpus to exist.
- `--service`: Also register an OS watcher on the spool directory — launchd
  `QueueDirectories` on macOS, a systemd `.path` unit with `DirectoryNotEmpty=`
  on Linux — draining with `--max-embedding-batch 16`. This picks up work left
  over after a reboot or a failed spawn. The batch cap matters because an
  interactive sync auto-tunes to the machine, which is right when someone is
  watching, while a background drain is not: an uncapped one drove swap to 13GB
  of 14.3GB on a real burst, where a single large markdown file added 4.4GB of
  RSS. Registration is best-effort — an unsupported platform is reported, not
  fatal.

  Both watchers relaunch the drain for as long as the watched directory holds
  anything, so it holds queued entries and nothing else:
  `~/.local/share/arcaneum/spool/<corpus>/queue/`. Entries a worker is
  indexing move to `claimed/` (returned to the queue if the batch fails, or by
  the next worker if one dies), and entries waiting for their branch move to
  `deferred/` until the hook sees the branch checked out again. The worker
  lock, temp files and the old per-repo layout (migrated on the next drain)
  stay out of the queue. Watchers registered by an older arc watched the whole
  corpus directory, which is never empty, and relaunched a drain about every
  10 seconds indefinitely; `arc corpus hook install` re-registers an existing
  watcher on the queue, with or without `--service`.

**Uninstall options:**

- `--repo PATH`: Repository to uninstall from (default: current directory)
- `--hook NAME`: Only remove from this hook point (default: all of them)
- `--service`: Also remove the OS watcher

**Coexistence:** the block is delimited by marker comments and appended to any
hook that already exists, so your own hook keeps working, installing twice does
not duplicate it, and uninstall removes only its own block. `core.hooksPath` is
respected. One repo can feed several corpora.

**Backfill:** a hook only sees future commits (install sets the mark to the
branch tip), so files already committed stay unindexed until you run one real
sync with the branch checked out:

```bash
arc corpus sync MyCorpus /path/to/repo --background
```

The guided install offers to do this for you.

**Ad hoc equivalent:** `--changed-since` does the same diff without a hook:

```bash
arc corpus sync MyCorpus --changed-since HEAD              # last commit
arc corpus sync MyCorpus --changed-since ORIG_HEAD..HEAD   # since a pull
```

A merge commit given to `--changed-since` reports what the merge brought in:
its diff from the first parent.

**Internal:** `arc corpus hook spool <name> --repo PATH --branch NAME` queues
what the branch gained since the mark and advances it; it does nothing while
another branch is checked out. With no usable mark (never written, or naming a
commit gc has removed) it queues the tip commit's own changes. Hooks installed
before branch pinning call `--changed-since REV` or `--between OLD NEW`
instead. The installed hook calls these; you should not need to.

The mark is compared as two trees, not as a walk of the commits in between,
because a history rewrite is a tree change: walking the rewritten commits
misses a file whose only commit was dropped (it has vanished from the working
tree and must be de-indexed) while re-reporting commits that were merely
replayed with identical content.

### Corpus Repair

Selectively detect and re-index only files for which verification recommends an
automatic repair. This includes incomplete or duplicated chunks, garbled or
dropped-out extraction, stale source metadata, missing quality manifests
(PDF and code; markdown indexing does not write one), sub-floor or dropped
chunks, and duplicate PDF sources. Stale indexing policy
remains visible but policy-only files are deferred unless explicitly included:

```bash
arc corpus repair MyCorpus                            # Detect and fix quality issues
arc corpus repair MyCorpus --dry-run                  # Preview what would be repaired
arc corpus repair MyCorpus --include-stale-policy     # Also migrate policy-only files
arc corpus repair MyCorpus --quality-threshold 0.5    # More aggressive detection
arc corpus repair MyCorpus --verbose                  # Show per-file quality scores
```

**Options:**

- `--quality-threshold`: Text quality score threshold (0.0-1.0, default: 0.9)
- `--dry-run`: Show the exact files that would be repaired without making changes
- `--include-stale-policy`: Also re-index files whose only issue is stale or
  missing indexing policy
- `--prune-orphans`: In the parity step of a MeiliSearch corpus, delete
  MeiliSearch documents for files gone from both Qdrant and disk (see
  [Corpus Parity](#corpus-parity)); a Qdrant text corpus has none to prune
- `--force-prune`: Like `--prune-orphans`, but also prune files whose
  directory is missing
- `--gpu`: Opt into accelerator embedding. CPU is the stable default.
- `--max-embedding-batch`: Cap embedding batch size
- `--remote-embed` / `--local-embed`: Route this repair's document embedding as
  for `arc corpus sync` (see [Remote Embedding Workers](#remote-embedding-workers))
- `--no-auto-deploy`: Do not update remote workers running other code, as for
  `arc corpus sync`
- `--background`: Run below interactive work, as for `arc corpus sync`
- `--verbose`: Show per-file old → new quality scores
- `--json`: Output JSON format

**How it works:**

1. Scans persisted chunks and manifests for structural, policy, and PDF quality issues
2. Selects files with content, structural, source, or quality defects; policy-only
   findings are reported and deferred unless `--include-stale-policy` is present
3. Re-extracts affected files (with auto-OCR for garbled text from corrupt fonts)
4. Consolidates content-identical PDFs into one canonical searchable chunk set
   while retaining every physical path as an auditable alias
5. Compares new quality to old — only replaces degraded extraction if improved
6. Reports per-file results (improved, consolidated, skipped, or incomplete)
7. Restores parity, as `arc corpus parity --verify` does, by the corpus's text
   backend. On a MeiliSearch corpus, files missing from MeiliSearch, or with a
   different chunk count there, are re-copied from Qdrant without re-embedding;
   files missing from Qdrant are re-embedded if they still exist on disk,
   otherwise skipped and reported (or pruned from MeiliSearch with
   `--prune-orphans`). A Qdrant text corpus keeps its text in its chunk points,
   so the step makes no MeiliSearch call: it ensures the Qdrant text index
   (recreating a missing one) and reports its text coverage

Both steps run under the corpus write lock, and `--dry-run` previews both. If
the content step fails, the parity step does not run. With `--json` the output
is one document: the content repair result, with the parity result under
`data.parity` (`status` is `success`, `skipped` when a MeiliSearch corpus is
missing from one system, `warning` when a Qdrant text corpus's coverage is
incomplete, or `error`). A parity failure exits 1.

There is no separate `--only-corrupt` switch: ordinary `repair` already excludes
policy-only migration while retaining incomplete chunks, corrupt extraction,
duplicates, and other actionable defects. Preview its selected file set before
writing with:

```bash
arc corpus repair MyCorpus --dry-run --json
```

Use `--include-stale-policy` when intentionally migrating legacy manifests or
reindexing unchanged files after an extraction/chunking policy change.

For duplicate PDFs, canonical selection is deterministic. Sync, repair, parity,
export, and stale-path pruning expose one searchable document while manifests
retain all source aliases. If the canonical file disappears during a parity
sync, a live alias is promoted without deleting or re-embedding the shared
content; failed read-back rolls the promotion back before the old manifest is
removed.

**Duplicated chunks:**

A file re-indexed before chunk IDs became deterministic keeps both copies of
every chunk — the second pass appended instead of overwriting. Those documents
are over-represented in search results, and the file's manifest disagrees with
what is actually stored.

Repair detects this by counting points per `chunk_index` rather than checking
coverage, and re-indexes affected files with `--force` so the stale copies are
deleted first:

```bash
# List affected files and their surplus chunk counts
arc corpus repair MyCorpus --dry-run

# Repair them
arc corpus repair MyCorpus
```

```text
⚠ Found 4 files with duplicated chunks
  /path/to/paper.pdf (69 surplus chunks)
```

`arc corpus verify` reports the same files, with `duplicate_items` and a
per-file `duplicate_chunk_count` in `--json` output. Note that
`arc corpus parity` will *not* surface this: once the duplicates have been
copied to MeiliSearch, both systems agree, which is what a cross-system check
is measuring.

**GPU and Apple Silicon:**

Large models like `jina-code-1.5b` (1.5B params) may cause system instability on Macs with
limited unified memory when GPU is enabled. CPU is the stable default; use `--gpu`
only when accelerator throughput is worth the memory-risk tradeoff, or switch to a
smaller model like `bge` (0.3B params).

**Memory Diagnostics:**

The verbose output includes a `mem:` line per file with rss, MPS driver, and
system pressure deltas. That probe only fires *after* a file completes — if the
GPU hangs mid-encode (common on machines with high baseline memory pressure),
no telemetry is captured. The `--mem-probe-interval` flag starts a background
thread that writes JSONL snapshots on a fixed cadence and survives hostile
encode loops:

```bash
# Snapshot every second to ~/.arcaneum/logs/arc-mem-<utc>-<pid>.jsonl
arc corpus sync MyCorpus /path --mem-probe-interval 1 --verbose

# Or via env var (no command change)
ARC_MEM_PROBE_INTERVAL=1 arc corpus sync MyCorpus /path --verbose

# Custom path / stderr
arc corpus sync MyCorpus /path --mem-probe-interval 1 --mem-probe-log /tmp/mem.jsonl
arc corpus sync MyCorpus /path --mem-probe-interval 1 --mem-probe-log -
```

Each line is a JSON object with `ts`, `phase` (e.g. `encoding:foo.pdf:qwen3-embed`,
`indexing:foo.pdf`), `rss`, `mps_current`, `mps_driver`, `sys_used_pct`, and
related fields. The output file is line-buffered so partial data survives a
SIGKILL from macOS jetsam.

After a hang or crash, inspect the log to find when pressure ramped:

```bash
jq -r '[.ts, .phase, .rss, .sys_used_pct] | @tsv' \
  ~/.arcaneum/logs/arc-mem-*.jsonl | tail -50
```

Mid-run, you can also send `kill -USR1 <pid>` to dump full memory state plus
thread stacks to stderr (useful when a single encode call has hung).

### Corpus Migrate-Text

Move a corpus's text search between MeiliSearch and Qdrant, keeping every vector:

```bash
arc corpus migrate-text MyCorpus --to qdrant --dry-run   # Checks, reconcile and coverage count; writes nothing
arc corpus migrate-text MyCorpus --to qdrant             # Move text search to Qdrant
arc corpus migrate-text MyCorpus --to meili              # Switch back and refill MeiliSearch
arc corpus migrate-text MyCorpus --finalize              # Delete the retained MeiliSearch index
arc corpus migrate-text --all --to qdrant --dry-run      # Check every corpus on meili
arc corpus migrate-text --all --to qdrant                # Move every corpus on meili to Qdrant
arc corpus migrate-text --all --finalize                 # Finalize every corpus on qdrant
```

**Options:**

- `--to qdrant|meili`: The text backend to move the corpus to
- `--all`: Instead of one corpus, every corpus not already on the target:
  those on `meili` for `--to qdrant`, those on `qdrant` for `--finalize`.
  `--all --to meili` is refused; roll back one corpus at a time
- `--finalize`: Delete the MeiliSearch index a qdrant corpus retains; refused
  unless the corpus is on qdrant
- `--dry-run`: Run the checks, the reconcile and the coverage count; write nothing
- `--verbose`: Show per-file refill details
- `--json`: Output JSON format

`--to meili` and `--finalize` need MeiliSearch, so both are refused while
`meilisearch.enabled` is `false`.

**How it works:**

`--to qdrant` needs Qdrant 1.20, the corpus on `meili` and MeiliSearch in
parity (otherwise it names the `arc corpus repair` run). It copies MeiliSearch's
text into chunk points that lack it, builds the text index, requires complete
coverage, proves a 1% sample (at least 200) of chunks findable by their own
text, then switches the corpus. An interrupted run leaves the corpus on `meili`;
rerun it. MeiliSearch's index is kept until `--finalize`. `--to meili` switches
back and refills MeiliSearch from Qdrant.

`--all` runs the corpora one at a time, each under its own lock (none on
`--dry-run`). A corpus that stops is reported and skipped and the rest go on;
the summary names each failure and the exit is non-zero if any failed. Under
`--json`, `data.results` holds one entry per corpus: `corpus`, `ok`, its
`report`, and `error` when it stopped. See
[Moving to Qdrant-only text search](qdrant-only-text.md) for the full path.

### Corpus Parity

Check and restore parity between Qdrant and MeiliSearch indexes without scanning
a directory. This is useful when one index gets out of sync with the other.
A `qdrant` corpus has no MeiliSearch side: its parity ensures the text index
(not on `--dry-run`) and reports its coverage, with no MeiliSearch read or
write.

```bash
# Check parity status (dry-run, no changes)
arc corpus parity MyCorpus --dry-run

# Restore parity with verbose output
arc corpus parity MyCorpus --verbose

# JSON output for scripting
arc corpus parity MyCorpus --json
```

**How it works:**

- Compares indexed file paths in both Qdrant and MeiliSearch
- Backfills missing entries in each direction:
  - **Qdrant -> MeiliSearch**: Copies metadata from Qdrant (no file access needed)
  - **MeiliSearch -> Qdrant**: Re-chunks and embeds files (requires file access)
- Files that don't exist on disk are skipped with a warning
- Differences are checked against the chunks Qdrant actually stores, not just
  its file records: an empty file (a record with no chunks) needs no
  backfill, and a file whose chunks are stored but whose record is missing
  gets the record rebuilt from those chunks instead of being re-embedded
  (`would_rebuild_manifests` on `--dry-run`, `manifests_rebuilt` otherwise).
  `arc corpus sync --parity` does the same
- With `--prune-orphans`, MeiliSearch-only files that are also gone from disk
  have their MeiliSearch documents deleted. A file is pruned only when Qdrant
  holds no chunks for it and no manifest names it as a duplicate PDF's
  canonical path. Files whose directory is also missing are kept, since that
  more often means an unmounted volume than a deletion; `--force-prune`
  prunes them too. `--dry-run` lists what would be pruned
  (`would_prune_orphans` and `orphans_kept_dir_missing` in JSON)
- Holds the corpus write lock while writing, like `sync` and `repair`
  (`--dry-run` takes no lock)
- Without NAME, `--json` prints one summary document; each `results` entry
  carries that corpus's backfill counts

**Options:**

- `--dry-run`: Show what would be backfilled without making changes
- `--verify`: Compare per-file chunk counts between systems (detects partial
  uploads). Without it, only file *paths* are compared, so a file present in
  both systems with differing chunk counts is not noticed. This counts real
  Qdrant points rather than reading each file manifest's cached `chunk_count`,
  so it is slower on large corpora but is not fooled by a stale manifest.
- `--repair-metadata`: Repair git metadata in MeiliSearch (code corpora only):
  - Backfills missing `git_project_identifier` from Qdrant
  - Computes and repairs `git_version_identifier` for version-aware search
- `--create-missing`: Create missing MeiliSearch indexes for qdrant_only corpora
- `--confirm`: Skip confirmation prompt when processing all corpora
- `--prune-orphans`: Delete MeiliSearch documents for files gone from both
  Qdrant and disk (see above)
- `--force-prune`: Like `--prune-orphans`, but also prune files whose
  directory is missing
- `--verbose`: Show detailed progress for each file
- `--json`: Output JSON format for scripting

**Example output:**

```text
Checking parity for corpus 'Papers'...
Corpus type: pdf, Models: arctic-m

Index Status:
  Files in both systems:     150
  Files in Qdrant only:      5
  Files in MeiliSearch only: 3

Backfilling 5 files to MeiliSearch...
  ✓ document1.pdf: 12 chunks
  ✓ document2.pdf: 8 chunks

Backfilling 3 files to Qdrant...
  ⚠ report.pdf: File not found, skipping
  ✓ notes.pdf: 15 chunks

✅ Parity restored for corpus 'Papers'
   Backfilled to MeiliSearch: 5 files (47 chunks)
   Backfilled to Qdrant: 2 files (23 chunks)
   Skipped (not found): 1 file
```

**All-Corpora Mode:**

When run without a corpus name, parity discovers all corpora and processes them:

```bash
# Discover and process all corpora
arc corpus parity

# Preview all corpora status
arc corpus parity --dry-run

# Process all without confirmation prompt
arc corpus parity --confirm
```

**Creating Missing Indexes:**

The `--create-missing` flag promotes single-sided Qdrant collections into full corpora
by automatically creating missing MeiliSearch indexes:

```bash
# Preview what indexes would be created
arc corpus parity --create-missing --dry-run

# Create missing indexes and sync
arc corpus parity --create-missing

# Single corpus: create missing index if needed
arc corpus parity MyCorpus --create-missing
```

This is useful when you have Qdrant collections that were indexed before MeiliSearch
was set up (`meili` corpora only; a `qdrant` corpus needs no MeiliSearch index).

**Note:** `meili_only` corpora cannot be auto-created because creating a Qdrant
collection requires specifying `--type` and `--model`. These must be created manually
with `arc corpus create`.

### Corpus Items

List all indexed items in a corpus with their status: parity between Qdrant and
MeiliSearch for a `meili` corpus, text index coverage for a `qdrant` corpus:

```bash
# Human-readable table output
arc corpus items MyCorpus

# JSON output for automation
arc corpus items MyCorpus --json
```

**Features:**

- **Type-aware output**: Different displays for code vs PDF/markdown corpora
- **Parity status**: Shows sync status for each item (synced, mismatch, qdrant_only, meili_only)
- **Chunk counts**: Shows chunks in each system (Q and M columns); a `qdrant`
  corpus shows Qdrant chunks and searchable chunks (Q and S columns)
- **Deduplication**: Groups chunks by file/repository

**Code Corpus Output:**

| Project | Branch  | Commit       | Q     | M     | Status   |
| ------- | ------- | ------------ | ----- | ----- | -------- |
| my-app  | main    | a1b2c3d4e5f6 | 1,532 | 1,532 | synced   |
| my-lib  | develop | f6e5d4c3b2a1 | 847   | 800   | mismatch |

**PDF/Markdown Corpus Output:**

| File               | Size  | Q  | M  | Status      |
| ------------------ | ----- | -- | -- | ----------- |
| research-paper.pdf | 2.3MB | 42 | 42 | synced      |
| documentation.md   | 15KB  | 8  | 0  | qdrant_only |

**Status Values:**

- `synced`: Same chunk count in both systems
- `mismatch`: Different chunk counts (may indicate partial upload)
- `qdrant_only`: Item exists only in Qdrant
- `meili_only`: Item exists only in MeiliSearch

A `qdrant` corpus reports `synced`, `coverage_gap`, `text_index_missing`, or
`unknown` instead.

### Corpus Verify

Verify corpus health: the Qdrant collection, plus the MeiliSearch index of a
`meili` corpus or the text index coverage of a `qdrant` corpus:

```bash
# Basic health check
arc corpus verify MyCorpus

# Detailed output with file-level results
arc corpus verify MyCorpus --verbose

# Filter by project (code corpora only)
arc corpus verify MyCode --project my-app

# JSON output for automation
arc corpus verify MyCorpus --json

# Re-read source PDF metadata and fail CI when any issue remains
arc corpus verify MyCorpus --deep --strict --json
```

**Features:**

- **Qdrant health check**: Verifies chunk completeness for all indexed items
- **MeiliSearch health check** (`meili` corpus): Verifies index accessibility
  and document retrieval
- **Text index coverage** (`qdrant` corpus): Replaces the MeiliSearch check and
  parity; MeiliSearch is never read
- **Parity status** (`meili` corpus): Reports whether both systems have the corpus
- **Detailed diagnostics**: Shows warnings for configuration issues
- **PDF quality by default**: Reports garbled/dropout files, dropped or
  sub-floor chunks, duplicate sources, stale policies, stale extractions,
  incomplete files, and missing quality manifests from persisted index state.
  `kept_sub_floor_chunks` counts short chunks the chunker keeps on purpose, such
  as a one-entry references section; they are not a defect. A sub-floor chunk
  that re-indexing would only reproduce still counts, but its file carries the
  `sub_floor_unrepairable` warning in `--json`, and `repair` does not select the
  file for it
- **Deep verification**: `--deep` additionally compares source hashes and PDF
  page counts with files on disk

Verification reports issues with exit status 0 by default so it remains useful
as an interactive diagnostic. Pass `--strict` to return status 1 for any quality
or service issue in CI and agent workflows.

`stale_extraction_files` counts PDFs whose stored manifest names the
`pymupdf_normalized` extractor but has no `fallback_reason` field. Every
manifest written since the column-order fix records that field, so these were
extracted while normalized extraction still merged side-by-side columns into
one line. They are unhealthy and repairable; `arc corpus repair` re-extracts
them, and `arc corpus sync NAME --from-index 'method=pymupdf_normalized,!fallback'`
re-extracts only them.

`dropped_chunks` is a legacy-v1 fidelity counter for indexes that omitted whole
replacement-heavy chunks. Current indexers preserve nearby text and therefore
normally report zero; the field remains visible while legacy manifests exist.

**Example Output:**

```text
Verifying Qdrant collection 'MyCorpus'...
Verifying MeiliSearch index 'MyCorpus'...
Comparing items across both systems...

Corpus: MyCorpus
Overall Status: Healthy

Qdrant Collection:
  Status: Healthy
  Items: 150 (150 complete)

MeiliSearch Index:
  Status: Healthy
  Documents: 2,847
  Sample retrieval: OK

Parity:
  Status: synced
  Items: 150 synced

All checks passed
```

**Options:**

- `--verbose` / `-v`: Show detailed file-level verification results
- `--project`: Filter by project identifier (code corpora only)
- `--json`: Output JSON format for scripting

**JSON Output Format:**

```json
{
  "status": "success",
  "message": "Corpus 'MyCorpus' is healthy",
  "data": {
    "corpus": "MyCorpus",
    "overall_healthy": true,
    "parity_status": "synced",
    "parity": {
      "status": "synced",
      "summary": {"synced": 150, "mismatch": 0, "qdrant_only": 0, "meili_only": 0},
      "items": []
    },
    "qdrant": {
      "collection": "MyCorpus",
      "type": "pdf",
      "is_healthy": true,
      "total_points": 2847,
      "total_items": 150,
      "complete_items": 150,
      "incomplete_items": 0
    },
    "meilisearch": {
      "is_healthy": true,
      "document_count": 2847,
      "is_indexing": false,
      "sample_accessible": true,
      "issues": [],
      "warnings": []
    }
  }
}
```

**Parity:** when both systems hold the corpus, verify compares chunk counts per
item (per file, or per git project for code corpora), the same comparison as
`arc corpus items`. `parity_status` is one of:

- `synced`: every item has the same chunk count in Qdrant and MeiliSearch
- `mismatch`: at least one item differs; `parity.items` lists each one as
  `mismatch`, `qdrant_only`, or `meili_only`, and the corpus is reported
  unhealthy. `arc corpus repair` restores parity
- `unknown`: the comparison could not run; `parity.reason` says why
- `qdrant_only` / `meili_only`: the corpus exists in only one system

With `--project`, parity covers only that project. Parity checks chunk counts,
not content quality; quality problems are reported under `quality`.

### Corpus Doctor

Check every corpus (or the named ones) and list the command that fixes each
problem. Read-only: nothing is written.

```bash
arc corpus doctor                         # Check all corpora
arc corpus doctor PapersFast NextLit      # Check only these
arc corpus doctor --verbose               # Include informational findings and counts
arc corpus doctor --strict --json         # Exit 1 if any corpus needs action
```

For each corpus, doctor runs the checks of `arc corpus verify` (stored content
quality; plus Qdrant/MeiliSearch parity on `meili` corpora) and looks for
MeiliSearch documents whose files are gone from both Qdrant and disk (`meili`
corpora only). It fails fast if either service is
unreachable, since every corpus would otherwise look one-sided.

Each corpus is reported as `ok`, `needs_action`, or `error` (a check failed).
Findings map to commands:

| Finding | Command |
| --- | --- |
| Files need re-indexing (incomplete, duplicate, degraded) | `arc corpus repair NAME` |
| PDFs extracted before the column-order fix, with no other defect | `arc corpus sync NAME --from-index 'method=pymupdf_normalized,!fallback'` |
| Items differ between Qdrant and MeiliSearch (`meili` corpus) | `arc corpus repair NAME` |
| MeiliSearch documents for files gone from Qdrant and disk | `arc corpus repair NAME --prune-orphans` |
| Corpus exists only in Qdrant | `arc corpus parity NAME --create-missing` |
| Corpus exists only in MeiliSearch | create the collection, then re-sync (manual) |
| Healthy files under a stale indexing policy | optional: `arc corpus repair NAME --include-stale-policy` |
| Orphaned files whose directory is missing | optional: mount the volume, or `arc corpus repair NAME --force-prune` |
| Files degraded after OCR, recovery exhausted | informational, no command |

Required commands are combined per corpus (for example
`arc corpus repair NAME --prune-orphans`). Optional commands are listed
separately because they migrate policy or could delete documents for files on
an unmounted volume. Preview any repair with `--dry-run` first.

Corpora are checked four at a time, so a sweep takes about as long as verifying
the largest corpus (roughly 7 minutes for 1.3M chunks across 15 corpora).
Verifier warnings about individual files are hidden unless `--verbose`; their
findings still appear as counts.

Doctor uses stored quality data, like `verify` without `--deep`;
`arc corpus repair --dry-run` re-reads sources and can select more files. For
code corpora, parity is compared per git project, so orphaned files are not
counted separately (repair's file-level parity step still handles them).

JSON output is one document: `data.corpora` holds each corpus's `status`,
`findings` (`code`, `severity`, `message`, `count`, `command`), `commands`, and
`optional_commands`; `data.summary` counts statuses; `data.commands` and
`data.optional_commands` collect them across corpora.

### Corpus Jobs

List the indexing work running on this machine, and hook work still queued.
Read-only: it never takes a lock, so it cannot delay or block the jobs it lists.

```bash
arc corpus jobs           # Table of running jobs, then queued hook work
arc corpus jobs --json    # data.jobs and data.queued
```

```text
CORPUS    KIND   PID    ELAPSED  COMMAND
arcaneum  write  48211  4m 12s   arc corpus sync arcaneum /path/to/arcaneum --parity
Claude    drain  50102  31s      arc drain Claude (batch 2, 14 files)

Queued hook work:
  arcaneum: 3 queued
```

A `write` job holds the corpus write lock (`sync`, `repair`, `delete`,
`parity`); a `drain` job is a hook-spawned worker draining the spool. Jobs are
read from the pid records those locks keep, and listed only while the pid is
alive and is still the process that wrote the record, so a crashed job or a
reused pid never shows as running. Queued work counts spool entries as
`queued`, `claimed` (being indexed; `orphaned` when no drain is running, and
the next drain reclaims them), and `deferred` (waiting for a pinned branch).

### Corpus Delete

Delete a corpus's Qdrant collection and any MeiliSearch index of the same name:

```bash
# With confirmation prompt
arc corpus delete MyCorpus

# Skip confirmation (for scripts)
arc corpus delete MyCorpus --confirm

# JSON output
arc corpus delete MyCorpus --confirm --json
```

**Behavior:**

- Checks if either the Qdrant collection or a MeiliSearch index exists
- Prompts for confirmation before deleting (unless `--confirm` is passed)
- Deletes each that exists; if one fails, continues with the other
- Reports partial deletion if only one system was deleted
- Takes the corpus write lock before deleting (but not across the confirmation
  prompt, so it never blocks a running sync on a human). `--no-wait` fails
  immediately when a sync holds the lock, and `--lock-timeout <seconds>` bounds
  the wait (default: 600).

## Collection Management Examples

### Create Collection

```bash
# Create collection with type (model inferred automatically)
arc collection create pdf-docs --type pdf

# Create with specific model (optional override)
arc collection create pdf-docs --type pdf --model qwen3-embed

# With custom HNSW parameters
arc collection create pdf-docs --type pdf --hnsw-m 16 --hnsw-ef 100

# Store vectors on disk (for large collections)
arc collection create pdf-docs --type pdf --on-disk
```

`--type` is **required**. `arc corpus create` and `arc indexes create` require it
the same way.

**Model Inference:** If `--model` is not specified, the model is automatically inferred from `--type`:

- `--type pdf` → `arctic-m` (stable FastEmbed document retrieval)
- `--type code` → `jina-code` (stable FastEmbed code retrieval)
- `--type markdown` → `arctic-m` (stable FastEmbed document retrieval)

### List Collections

```bash
# Simple list (shows name, model, and point count)
arc collection list

# Verbose output (adds collection type and vector details)
arc collection list --verbose

# JSON output for scripting
arc collection list --json
```

**Output includes:**

- **Name**: Collection name
- **Model**: Embedding model used (e.g., arctic-m, jina-code)
- **Points**: Number of indexed documents
- **Type** (verbose): Collection type (pdf, code, markdown)
- **Vectors** (verbose): Vector dimensions and distance metrics

### Collection Info

```bash
# Show collection details (including model and type)
arc collection info pdf-docs

# JSON output
arc collection info pdf-docs --json
```

Shows detailed information including collection type, model, point count, vector configuration, and HNSW index parameters.

### Delete Collection

```bash
# With confirmation prompt
arc collection delete pdf-docs

# Skip confirmation
arc collection delete pdf-docs --confirm
```

### List Collection Items

List all indexed files or repositories in a collection:

```bash
# Human-readable table output
arc collection items MyCode

# JSON output for automation
arc collection items MyCode --json
```

**Features:**

- **Type-aware output**: Different displays for code vs PDF/markdown collections
- **Metadata included**: File sizes, chunk counts, git information
- **Deduplication**: Shows unique files/repos (not individual chunks)
- **Efficient**: Batched retrieval for large collections

**Code Collections Output:**

Shows repositories with git metadata:

| Project | Branch  | Commit       | Chunks |
| ------- | ------- | ------------ | ------ |
| my-app  | main    | a1b2c3d4e5f6 | 1,532  |
| my-lib  | develop | f6e5d4c3b2a1 | 847    |

**PDF/Markdown Collections Output:**

Shows files with size information:

| File               | Size   | Chunks |
| ------------------ | ------ | ------ |
| research-paper.pdf | 2.3MB  | 42     |
| documentation.md   | 15.2KB | 8      |

**JSON Output Format:**

```json
{
  "status": "success",
  "message": "Found 2 items in collection 'MyCode'",
  "data": {
    "collection": "MyCode",
    "type": "code",
    "item_count": 2,
    "items": [
      {
        "git_project_name": "my-app",
        "git_project_identifier": "/path/to/my-app",
        "git_branch": "main",
        "git_commit_hash": "a1b2c3d4e5f6",
        "git_remote_url": "https://github.com/user/my-app",
        "chunk_count": 1532
      }
    ]
  }
}
```

**Use Cases:**

- Verify indexing completed successfully
- Audit collection contents
- Check which branches are indexed
- Count total chunks per file/repo
- Export collection metadata for reporting

### Export Collection

Export a collection to a portable format for migration or backup. The output
path `--output` / `-o` is **required** (`arc indexes export` likewise):

```bash
# Default: Compressed binary format (.arcexp)
arc collection export MyPDFs -o backup.arcexp

# Human-readable JSONL format (for debugging)
arc collection export MyPDFs -o backup.jsonl --format jsonl

# Filter by file path patterns
arc collection export MyPDFs -o reports.arcexp --include "*/reports/*.pdf"
arc collection export MyPDFs -o subset.arcexp --exclude "*/drafts/*"

# Filter code collections by repo
arc collection export MyCode -o arcaneum.arcexp --repo arcaneum
arc collection export MyCode -o main-only.arcexp --repo arcaneum#main

# Combined filters
arc collection export MyCode -o subset.arcexp \
    --include "*/src/*" \
    --repo arcaneum#main \
    --exclude "*/test/*"

# Detached export (strips root prefix for shareable archives)
arc collection export MyCode -o shareable.arcexp --detach

# JSON output for scripting
arc collection export MyPDFs -o backup.arcexp --json
```

**Filter Options:**

| Option               | Description                                  | Example                |
| -------------------- | -------------------------------------------- | ---------------------- |
| `--include`          | Include files matching glob (multiple = OR)  | `--include "*.pdf"`    |
| `--exclude`          | Exclude files matching glob (multiple = AND) | `--exclude "*/temp/*"` |
| `--repo`             | Filter by repo name (code collections)       | `--repo arcaneum`      |
| `--repo name#branch` | Filter by repo and branch                    | `--repo arcaneum#main` |
| `--detach`           | Strip root prefix, store relative paths      | `--detach`             |

**Export Formats:**

| Format | Extension | Size         | Use Case                    |
| ------ | --------- | ------------ | --------------------------- |
| Binary | `.arcexp` | ~10x smaller | Migration, backup (default) |
| JSONL  | `.jsonl`  | Larger       | Debugging, inspection       |

### Import Collection

Import a collection from an export file:

```bash
# Import to original collection name
arc collection import backup.arcexp

# Import to different collection name
arc collection import backup.arcexp --into MyPDFs-restored

# Import detached export with new root path
arc collection import shareable.arcexp --attach /home/bob/projects

# Remap paths for cross-machine migration
arc collection import backup.arcexp --remap /Users/alice/docs:/home/bob/docs

# Multiple path remappings
arc collection import backup.arcexp \
    --remap /Users/alice/repos:/home/bob/repos \
    --remap /Users/alice/docs:/home/bob/documents

# JSON output for scripting
arc collection import backup.arcexp --json
```

**Path Handling Options:**

| Option            | Description                    | Use Case                 |
| ----------------- | ------------------------------ | ------------------------ |
| `--into`          | Target collection name         | Import to different name |
| `--attach`        | Prepend root to relative paths | For detached exports     |
| `--remap old:new` | Substitute path prefixes       | Cross-machine migration  |

**Format Auto-Detection:**

Import automatically detects file format (binary or JSONL) from file content.

**Cross-Machine Migration Workflow:**

```bash
# On source machine: Export with detach
arc collection export MyCode -o shareable.arcexp --detach
# Transfer shareable.arcexp to new machine...

# On target machine: Import with attach
arc collection import shareable.arcexp --attach /home/newuser/projects
```

**Path Remapping Workflow (non-detached):**

```bash
# On source machine: Export normally
arc collection export MyDocs -o backup.arcexp
# Transfer backup.arcexp to new machine...

# On target machine: Import with path remapping
arc collection import backup.arcexp \
    --remap /Users/alice:/home/bob \
    --into MyDocs-migrated
```

## PDF Indexing Examples

### Basic Usage

```bash
# CPU-first stable default
# Model is automatically retrieved from collection metadata
arc index pdf /path/to/pdfs --collection pdf-docs
```

### With OCR

```bash
arc index pdf /path/to/scanned-pdfs \
  --collection pdf-docs \
  --ocr-language eng

# Control OCR parallelism (default: cpu_count)
arc index pdf /path/to/scanned-pdfs \
  --collection pdf-docs \
  --ocr-language eng \
  --ocr-workers 4
```

- `--ocr-workers`: Parallel OCR workers for page processing (default: `cpu_count`).
  Only affects scanned PDFs that actually need OCR; text-native PDFs ignore it.

### Reduce Token Usage

```bash
# Skip markdown conversion, only normalize whitespace
arc index pdf /path/to/pdfs --collection pdf-docs --normalize-only
```

- `--normalize-only`: Skip markdown conversion and only normalize whitespace.
  Trades markdown structure (headings, lists, tables) for up to 47% fewer tokens
  per chunk. Use when the structure does not matter for retrieval.

### Force Reindex

```bash
arc index pdf /path/to/pdfs \
  --collection pdf-docs \
  --force
```

### Performance Tuning

**Maximum throughput:**

```bash
arc index pdf /path/to/pdfs \
  --collection pdf-docs \
  --embedding-batch-size 500 \
  --process-priority low
```

Note: Larger embedding batches (300-500) improve throughput 10-20%. Process priority is for background indexing.

### GPU Control

```bash
# Default: CPU embedding for stable unattended indexing
arc index pdf /path/to/pdfs --collection pdf-docs

# Opt into accelerator embedding (MPS on Apple Silicon, CUDA on NVIDIA)
arc index pdf /path/to/pdfs --collection pdf-docs --gpu
```

**Note:** The `--model` flag is deprecated. Models are now set at collection
creation time with `arc collection create --type pdf`.

### Debug Mode

```bash
# Show all library warnings (including HuggingFace transformers)
arc index pdf /path/to/pdfs --collection pdf-docs --debug
```

## PDF Full-Text Indexing (MeiliSearch)

This section covers the optional MeiliSearch backend and needs
`meilisearch.enabled: true`. A default corpus already serves full-text search
from Qdrant (see [Optional MeiliSearch](#optional-meilisearch)).

Index PDFs to MeiliSearch for exact phrase and keyword search, complementing
semantic search in Qdrant. This mirrors the `arc collection` commands for Qdrant
with `arc indexes` commands for MeiliSearch.

### Basic Usage

```bash
# Create MeiliSearch index first (mirrors arc collection create)
arc indexes create pdf-docs --type pdf

# Index PDFs to MeiliSearch
arc index text pdf /path/to/pdfs --index pdf-docs
```

### Command Options

```bash
arc index text pdf <directory> --index <name> [options]
```

**Options:**

- `--index`: Target MeiliSearch index name (required)
- `--recursive / --no-recursive`: Search subdirectories (default: recursive)
- `--force`: Force reindex all files (skip change detection)
- `--ocr / --no-ocr`: Enable/disable OCR for scanned PDFs (default: enabled)
- `--ocr-language`: OCR language code (default: eng)
- `--batch-size`: Documents per batch upload (default: 1000)
- `--verbose`: Show detailed progress
- `--json`: JSON output for scripting

### Examples

```bash
# Index with OCR for scanned documents
arc index text pdf ./scanned-docs --index pdf-docs --ocr-language eng

# Force reindex all
arc index text pdf ./pdfs --index pdf-docs --force

# Disable OCR (text-only PDFs)
arc index text pdf ./text-pdfs --index pdf-docs --no-ocr

# JSON output
arc index text pdf ./pdfs --index pdf-docs --json
```

### Corpus Workflow (Recommended)

For comprehensive search, use corpus commands, which serve semantic and
full-text search from one corpus:

```bash
# Create corpus
arc corpus create pdf-docs --type pdf

# Sync the files
arc corpus sync pdf-docs /path/to/pdfs

# Semantic search (conceptual matches)
arc search semantic "machine learning" --corpus pdf-docs

# Full-text search (exact phrases)
arc search text '"neural network"' --corpus pdf-docs
```

### Separate Collection and Index (Manual - Advanced)

Alternatively, manage Qdrant and MeiliSearch separately (needs
`meilisearch.enabled: true`):

```bash
# Create both collection and index (mirrored commands)
arc collection create pdf-docs --type pdf      # Qdrant
arc indexes create pdf-docs --type pdf         # MeiliSearch

# Index to Qdrant (semantic search)
arc index pdf /path/to/pdfs --collection pdf-docs

# Index to MeiliSearch (full-text search)
arc index text pdf /path/to/pdfs --index pdf-docs

# Search (both use --corpus flag)
arc search semantic "machine learning" --corpus pdf-docs
arc search text '"neural network"' --corpus pdf-docs
```

## Model Selection

Model shape and retrieval quality at a glance. Quality figures are published
model scores; different benchmarks are not comparable across columns. Arcaneum
does not use model-table estimates as accelerator qualification evidence.

Two things worth knowing before picking a model:

- FastEmbed models (`arctic-m`, `jina-code`, `bge-*`, `mxbai-large`) use stable
  ONNX CPU by default. `--gpu` may request experimental CoreML on Apple Silicon,
  but provider placement may remain partly on CPU.
- SentenceTransformers models (`qwen3-embed`, `jina-code-0.5b`, etc.) use
  PyTorch CPU by default. `--gpu` may request experimental MPS or CUDA through a
  spawned worker. No combination is currently qualified as stable.

### Document Models (pdf/markdown)

| Model         | Dims  | Context | Retrieval quality¹          | Notes                                                                    |
| ------------- | ----- | ------- | --------------------------- | ------------------------------------------------------------------------ |
| `bge-small`   | 384D  | 512     | Lowest of the set           | Small FastEmbed model; stable ONNX CPU                                   |
| `arctic-m`    | 768D  | 512     | Good (MTEB Retrieval 54.9)  | **Default** — stable ONNX CPU, no extra install                          |
| `mxbai-large` | 1024D | 512     | Better (est.)               | Larger FastEmbed model                                                   |
| `gemma-embed` | 768D  | 2K      | Near-best (top open <500M)  | Gated repo; needs `arcaneum[sentence-transformers]` and authentication   |
| `qwen3-embed` | 1024D | 32K³    | Best (MTEB English v2 70.7) | Multilingual; needs `arcaneum[sentence-transformers]`                    |
| `stella`      | 1024D | -       | -                           | **Deprecated** — use `qwen3-embed`                                       |

### Code Models

| Model            | Dims  | Context | Retrieval quality² | Notes                                               |
| ---------------- | ----- | ------- | ------------------ | --------------------------------------------------- |
| `jina-code`      | 768D  | 8K      | Good               | **Default** — stable ONNX CPU, no extra install     |
| `jina-code-0.5b` | 896D  | 32K³    | Better (78.4 avg)  | 0.5B SentenceTransformers model                     |
| `jina-code-1.5b` | 1536D | 32K³    | Best (79.0 avg)    | 1.5B SentenceTransformers model                     |
| `codesage-large` | 1024D | 8K      | Better             | Remote-code SentenceTransformers model, 9 languages |
| `nomic-code`     | 3584D | 8K      | Best-in-class      | 7B model with substantial memory requirements       |

¹ Document quality: `arctic-m` is MTEB Retrieval nDCG@10 (v1 leaderboard);
`qwen3-embed` is MTEB English v2 mean (70.70, vs 69.43 for deprecated
stella). Different scales — use them as within-column tiers.
² Code quality: average over 25 code-retrieval benchmarks reported by Jina
for the jina-code-embeddings family.
³ Native model context; arcaneum caps `max_seq_length` to 8192 tokens to
bound attention memory, so longer inputs are truncated at 8192.

### Which model for which corpus?

- **Code**: `jina-code` (default) is the stable choice. Consider
  `jina-code-0.5b` for a different retrieval-quality tradeoff, but benchmark it
  on your corpus; its accelerator path is experimental.
- **Tech docs / PDFs / markdown (English)**: `arctic-m` (default) indexes on
  CPU with solid retrieval. Prefer `qwen3-embed` when you want the best
  retrieval quality, documents longer than 512 tokens per chunk, or have a
  GPU available for an explicit experiment. `gemma-embed` is another gated,
  optional model; neither has a blanket accelerator performance guarantee.
- **Multilingual or mixed corpora**: `qwen3-embed` (or `jina-v3` if you want
  a FastEmbed-only install).
- **Throughput-critical, quality-tolerant**: benchmark `bge-small` against the
  stable default on your hardware and corpus.

**Usage:**

```bash
# Create code collection (uses jina-code by default)
arc collection create MyCode --type code

# Or explicitly specify a higher-quality model
arc collection create MyCode --type code --model jina-code-0.5b
```

## Common Workflows

### Setup New Project (Recommended: Corpus)

```bash
# 1. Start services
arc container start

# 2. Create corpus (semantic and full-text search)
arc corpus create my-docs --type pdf

# 3. Sync documents
arc corpus sync my-docs ./documents

# 4. Search with semantic or full-text
arc search semantic "query" --corpus my-docs
arc search text "exact phrase" --corpus my-docs
```

### Setup New Project (Single System)

```bash
# 1. Start services
arc container start

# 2. Create collection (Qdrant only)
arc collection create my-docs --type pdf

# 3. Index documents
arc index pdf ./documents --collection my-docs
```

### Incremental Updates

```bash
# First run: indexes all PDFs
arc corpus sync my-docs ./docs

# Add new files to ./docs/...

# Second run: only indexes new/modified files
arc corpus sync my-docs ./docs
```

### JSON Output for Automation

```bash
# List collections
arc collection list --json | jq '.collections[].name'

# Index with JSON output
arc index pdf ./docs --collection my-docs --json > results.json

# Check results
jq '.stats.chunks' results.json
```

## Global Options

Most commands support:

- `--json`: Output JSON format (for scripting)
- `--verbose` / `-v`: Verbose output (show progress and stats, suppress library warnings)
- `--debug`: Debug mode (show all library warnings including transformers)
- `--help`: Show command help

### Indexing Options

Additional options for `arc index` commands:

**Basic Options:**

- `--gpu` / `--no-gpu`: Opt into accelerator embedding. `--no-gpu` is the default
  and can be passed explicitly to override a shell alias or script default.
- `--workers N`: Number of parallel upload workers (default: 4)
- `--depth N`: Git discovery depth — how far below the given path to search for
  git repositories (`arc index code`, `arc index text code`)
- `--force`: Force reindex all files (skip incremental sync)
- `--offline`: Use cached models only (no network calls)
- `--streaming`: Stream embeddings to Qdrant immediately (lower memory usage)
- `--prune`: Delete indexed entries whose source file no longer exists on disk
- `--chunk-size N`: Target chunk size in tokens (`arc index code` default: 400)
- `--chunk-overlap N`: Overlap between chunks in tokens (`arc index code` default: 20)

**Processing Order & Priority:**

- `--randomize`: Randomize file processing order (`arc index markdown`, `arc index pdf`).
  Useful when running several indexers in parallel so they don't contend on the
  same files.
- `--not-nice`: Disable process priority reduction for worker processes. Workers
  run at reduced priority by default so indexing stays in the background; pass
  this to let them compete at normal priority.

**Type-Specific Options:**

- `--preserve-images`: Extract images for future multimodal search
  (`arc index pdf` only; slower processing)
- `--profile`: Show pipeline performance profiling — stage breakdown and
  throughput (`arc index code` only)
- `--no-git`: Disable git-aware mode and use simple file-based indexing
  (`arc index text code` only)

**Performance Tuning:**

- `--embedding-batch-size N`: Batch size for embedding generation [default: 200]
  - Larger batches can increase memory and are not universally faster
  - Limited benefit from thread parallelism due to embedding lock (see Architecture Notes below)
- `--process-priority low|normal|high`: Process scheduling priority [default: normal]
  - Use `low` for background indexing to avoid blocking foreground tasks

**Memory Optimization:**

- `--streaming`: Upload embeddings immediately after each batch instead of accumulating all in memory
  - Reduces memory from O(total_chunks × vector_dim) to O(batch_size × vector_dim)
  - Recommended for large files or collections
  - Partial uploads can be recovered with `--verify` flag
- `--no-streaming`: Disable streaming and accumulate all embeddings before
  uploading. Uses more memory; use only when a single atomic upload matters.

**Note on Parallelism:** File and embedding worker flags were removed because they provided minimal benefit
due to the embedding lock (required for GPU thread-safety). The single-threaded embedding approach with
larger batches is actually more efficient. Use `--embedding-batch-size` for throughput tuning.

### GPU Acceleration

CPU embedding is the stable default. `--gpu` requests a backend allowed by the
deny-by-default capability matrix: PyTorch MPS/CUDA for SentenceTransformers or
experimental ONNX Runtime CoreML for FastEmbed on Apple Silicon. It does not
guarantee accelerator placement or improved throughput. MLX is unavailable, and
PDF layout inference is a separate process rather than an embedding backend.

See [Embedding acceleration and PDF layout workers](accelerators.md) for current
states, persistent-worker reap/fallback behavior, verbose diagnostics, safety
guidance, and reproducible benchmark artifacts.

**Request an experimental accelerator** for an observed run:

```bash
arc index pdf /path/to/pdfs --collection docs --gpu
```

## Exit Codes

- `0`: Success
- `1`: Error (with error message to stderr)

## Environment Variables

Configure via environment or `.env` file:

```bash
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=your-qdrant-api-key  # Optional: for secured/hosted Qdrant
MEILISEARCH_URL=http://localhost:7700
MEILISEARCH_API_KEY=your-api-key  # Optional: auto-generated if not set
```

Arcaneum also accepts `ARC_QDRANT_URL` and `ARC_QDRANT_API_KEY`; these take
precedence over the unprefixed Qdrant variables when both are set. Qdrant
credentials can also be stored in `~/.config/arcaneum/config.yaml` under
`qdrant.api_key`. On first default Qdrant config load, a legacy
`~/.arcaneum/config.yaml` is copied to the XDG config path if the XDG file does
not already exist.

`ARC_EMBED_ENDPOINTS=host[:port],...` replaces the configured remote embedding
endpoints for one process (empty disables the pool), and `ARC_EMBED_AUTHKEY`
sets their shared key. See [Remote Embedding Workers](#remote-embedding-workers).

Note: while MeiliSearch is enabled, `MEILISEARCH_API_KEY` is auto-generated on first
`arc container start` and stored in `~/.config/arcaneum/meilisearch.key`. You only need
to set it manually if you want to use a custom key or share the same key across machines.

## For Claude Code Agents

The `arc` CLI is the entrypoint for all Claude Code plugins and slash commands:

```bash
# These commands are available in Claude Code via slash commands
/arc:corpus create my-docs --type pdf
/arc:corpus sync my-docs ./documents
/arc:search semantic "machine learning" --corpus my-docs
/arc:search text "exact phrase" --corpus my-docs
```

See individual slash command files in the `plugin/commands/` directory for detailed usage.

## Full-Text Search (MeiliSearch)

This section covers the optional MeiliSearch backend (`meilisearch.enabled:
true`); a default corpus serves full-text search from its Qdrant collection.

Full-text search provides exact phrase matching, typo-tolerant keyword search, and filtered queries.

### Index Management Commands

MeiliSearch index commands mirror Qdrant collection commands:

| Qdrant (arc collection)   | MeiliSearch (arc indexes) |
| ------------------------- | ------------------------- |
| `arc collection create`   | `arc indexes create`      |
| `arc collection list`     | `arc indexes list`        |
| `arc collection info`     | `arc indexes info`        |
| `arc collection items`    | `arc indexes items`       |
| `arc collection verify`   | `arc indexes verify`      |
| `arc collection export`   | `arc indexes export`      |
| `arc collection import`   | `arc indexes import`      |
| `arc collection delete`   | `arc indexes delete`      |

### Create Index

```bash
# Create index with type-specific settings
arc indexes create source-code --type source-code
arc indexes create pdf-docs --type pdf
arc indexes create my-docs --type markdown

# JSON output
arc indexes create my-docs --type pdf --json
```

**Index Types:**

| Type            | Aliases    | Optimized For                    |
| --------------- | ---------- | -------------------------------- |
| `source-code`   | `code`     | Code with higher typo thresholds |
| `pdf-docs`      | `pdf`      | PDF documents with stop words    |
| `markdown-docs` | `markdown` | Markdown with headings search    |

### List Indexes

```bash
# List all indexes with document counts
arc indexes list

# JSON output for scripting
arc indexes list --json
```

**Output includes:**

- **Name**: Index name (uid)
- **Primary Key**: Document primary key field
- **Documents**: Number of indexed documents
- **Created**: Creation date

### Index Info

```bash
# Show detailed index information
arc indexes info source-code

# JSON output
arc indexes info source-code --json
```

Shows detailed information including:

- Document count and indexing status
- Searchable attributes configuration
- Filterable attributes for query filters
- Sortable attributes
- Typo tolerance settings

### Index Items

List all indexed files/documents in an index with chunk counts:

```bash
# Human-readable table output
arc indexes items MyIndex

# Limit number of items shown
arc indexes items MyIndex --limit 50

# Paginate through results
arc indexes items MyIndex --limit 50 --offset 100

# JSON output for automation
arc indexes items MyIndex --json
```

**Output includes:**

| File         | Language | Project | Chunks |
| ------------ | -------- | ------- | ------ |
| auth.py      | python   | myapp   | 12     |
| handlers.go  | go       | myapp   | 8      |
| document.pdf | -        | -       | 45     |

### Verify Index

Verify index health and integrity:

```bash
# Basic health check
arc indexes verify MyIndex

# JSON output for automation
arc indexes verify MyIndex --json
```

**Checks performed:**

- Index accessibility and document retrieval
- Searchable attributes configuration
- Filterable attributes availability
- Current indexing status

**Example output:**

```text
Index: MyIndex

Status: Healthy
Documents: 2,847
Searchable: 5 attributes
Filterable: 8 attributes
Sample retrieval: OK

All checks passed
```

### Export Index

Export index documents to JSONL file for backup or migration:

```bash
# Export to JSONL file
arc indexes export MyIndex -o backup.jsonl

# JSON output showing export stats
arc indexes export MyIndex -o backup.jsonl --json
```

**Export file format:**

- First line: Index metadata (name, primary key, settings)
- Subsequent lines: One document per line as JSON

### Import Index

Import documents from a previously exported JSONL file:

```bash
# Import to original index name
arc indexes import backup.jsonl

# Import to different index name
arc indexes import backup.jsonl --into MyIndex-restored

# JSON output
arc indexes import backup.jsonl --json
```

**Behavior:**

- Creates the index if it doesn't exist (using exported settings)
- Adds documents in batches for efficiency
- Preserves original index configuration

### Update Settings

Update index settings from a preset type. `--type` is **required**:

```bash
# Apply source-code settings to existing index
arc indexes update-settings MyIndex --type source-code

# Apply PDF settings
arc indexes update-settings MyIndex --type pdf

# JSON output
arc indexes update-settings MyIndex --type code --json
```

Use this to reconfigure an existing index with optimized settings for a different content type.

### Delete Index

```bash
# With confirmation prompt
arc indexes delete source-code

# Skip confirmation (for scripts)
arc indexes delete source-code --confirm

# JSON output
arc indexes delete source-code --confirm --json
```

### Git Project Management (Code Indexes)

For indexes containing git-aware source code, additional commands are available:

#### List Projects

```bash
# Show all indexed git projects
arc indexes list-projects MyCode

# JSON output
arc indexes list-projects MyCode --json
```

**Example output:**

| Project Identifier | Commit Hash      |
| ------------------ | ---------------- |
| arcaneum#main      | a1b2c3d4e5f6...  |
| mylib#develop      | f6e5d4c3b2a1...  |

#### Delete Project

Remove all documents for a specific git project/branch:

```bash
# Delete with confirmation
arc indexes delete-project arcaneum#main --index MyCode

# Skip confirmation
arc indexes delete-project myrepo#feature-x --index MyCode --confirm

# JSON output
arc indexes delete-project arcaneum#main --index MyCode --json
```

Other projects/branches in the same index are unaffected.

### Search

```bash
# Basic search
arc search text "authentication" --corpus source-code

# Exact phrase search (use quotes)
arc search text '"def authenticate"' --corpus source-code

# Multi-corpus search
arc search text "authentication" --corpus code1 --corpus code2

# With filter
arc search text "authentication" --corpus source-code --filter "language = python"

# With pagination
arc search text "query" --corpus source-code --limit 20 --offset 10

# JSON output
arc search text "query" --corpus source-code --json

# Verbose output (shows language, project metadata)
arc search text "query" --corpus source-code --verbose
```

**Filter Syntax:** see [Search Filters](#search-filters). The first three use
the neutral forms; on a MeiliSearch corpus text search also accepts native
MeiliSearch syntax, as in the last example:

```bash
# Single filter (the value is quoted for MeiliSearch)
--filter "language = python"

# Multiple conditions
--filter "language = python AND project = myapp"

# Numeric comparison (also page_number:gt:10)
--filter "page_number > 10"

# Either value (native MeiliSearch; MeiliSearch corpora only)
--filter "language = python OR language = rust"
```

### Configuration

While MeiliSearch is enabled, its API key is auto-generated on first
`arc container start` and stored in:

```text
~/.config/arcaneum/meilisearch.key
```

To override, set the environment variable:

```bash
export MEILISEARCH_API_KEY=your-custom-key
```

## Service Management

### Container Commands

Manage the Qdrant container service, and MeiliSearch's while
`meilisearch.enabled` is true:

```bash
# Start services
arc container start

# Stop services
arc container stop

# Check status
arc container status

# Back up indexed data
arc container backup

# Restore indexed data
arc container restore BACKUP_DIRECTORY

# Migrate Qdrant (and MeiliSearch, when enabled) data to the pinned image versions
arc container upgrade

# View logs
arc container logs

# Follow logs in real-time
arc container logs --follow

# Restart services
arc container restart

# Reset all data (WARNING: deletes all collections)
arc container reset --confirm
```

**Examples:**

```bash
# Start Qdrant before indexing
arc container start

# Check if healthy
arc container status

# View recent logs
arc container logs --tail 50

# Follow logs for debugging
arc container logs --follow

# Restart if having issues
arc container restart

# Back up Qdrant snapshots (and MeiliSearch indexes, when enabled)
arc container backup -o ./arcaneum-backup

# Restore from a backup directory
arc container restore ./arcaneum-backup

# Nuclear option: delete everything and start fresh
arc container reset --confirm
```

### Optional MeiliSearch

MeiliSearch is optional. A corpus on the `qdrant` text backend serves full-text
search from its Qdrant collection, so MeiliSearch is needed only by corpora on
`meili` and by the MeiliSearch-only `arc indexes` and `arc index text` commands.
Two settings in `~/.config/arcaneum/config.yaml` control it:

```yaml
meilisearch:
  enabled: false            # include MeiliSearch in containers, backups and health checks
corpus:
  default_text_backend: qdrant   # what `arc corpus create` uses without --text-backend
```

When a setting is absent, it is inferred. A stored MeiliSearch key
(`~/.config/arcaneum/meilisearch.key`, written by any earlier
`arc container start`) or a `MEILISEARCH_API_KEY` environment variable marks
an existing user: `enabled: true` and `default_text_backend: meili`. Without
either, a new user gets `enabled: false` and `default_text_backend: qdrant`,
and no key is generated. `arc container start` records the inferred values in
`config.yaml`, appending them and keeping the rest of the file, so the choice
does not change later.

With `enabled: false`:

- `arc container start`, `restart`, `status` and `upgrade` leave
  MeiliSearch out (its compose service sits behind the `meilisearch` profile);
  `stop` and `reset` still stop a MeiliSearch container left running.
- `arc container backup` skips MeiliSearch and `restore` names the
  MeiliSearch indexes it skipped.
- `arc corpus list`, `arc doctor` and `arc search text` neither contact
  MeiliSearch nor report it as down.
- `arc corpus create --text-backend meili` and
  `arc corpus migrate-text --to meili` or `--finalize` are refused.

The setting is refused while any corpus is still on `meili`:
`arc container start`, `arc corpus list` and `arc doctor` name each such corpus
and its `arc corpus migrate-text <corpus> --to qdrant` command. To turn
MeiliSearch off for good, follow
[Moving to Qdrant-only text search](qdrant-only-text.md): it migrates every
corpus with `arc corpus migrate-text --all --to qdrant`, verifies search,
finalizes, and removes MeiliSearch's container and volumes. To turn it back
on, set `enabled: true` and run `arc container start`.

**Backup & Restore Options:**

Both `arc container backup` and `arc container restore` accept:

- `--qdrant-url`: Qdrant URL
- `--meilisearch-url`: MeiliSearch URL
- `--qdrant-container`: Qdrant container name
- `--qdrant-timeout`: Qdrant operation timeout in seconds
- `--skip-meilisearch`: Operate on Qdrant snapshots only, leaving MeiliSearch
  untouched. Use when only the vector data matters, or when MeiliSearch is
  unavailable and would otherwise abort the run. Implied while
  `meilisearch.enabled` is `false`; restore then names the MeiliSearch indexes
  it skipped.
- `--json`: Output JSON format

`arc container backup` additionally accepts:

- `--output`, `-o`: Backup directory to create (overrides configured `backup.path`)
- `--dry-run`: Preview the resolved destination, Qdrant collections, MeiliSearch
  indexes, and orphaned snapshot cleanup commands. Queries running services without
  creating backup files, snapshots, or credentials. Checks that MeiliSearch is idle;
  requires an existing API key unless `--skip-meilisearch` is used. An existing
  output directory is rejected, as it would be for a real backup.

`arc container restore` additionally accepts:

- `--meilisearch-timeout`: MeiliSearch task timeout in seconds. Raise this when
  restoring large indexes whose import tasks exceed the default.

```bash
# Preview a backup, including any orphaned snapshot names
arc container backup --dry-run
arc container backup --dry-run --json

# Back up only Qdrant, against a non-default endpoint
arc container backup -o ./qdrant-only --skip-meilisearch --qdrant-url http://localhost:6333

# Restore a large backup, allowing more time for MeiliSearch tasks
arc container restore ./arcaneum-backup --meilisearch-timeout 600
```

**Backup maintenance:**

```bash
# List backups in the configured backup.path (or the default backup root)
arc container backup-list
arc container backup-list --root /Volumes/Manual/Arcaneum --json

# Verify one backup locally, without running Docker or either database service
arc container backup-verify /Volumes/Manual/Arcaneum/20261010T151258Z

# Preview retention, then apply the same policy
arc container backup-prune --keep 5 --older-than 30 --dry-run
arc container backup-prune --keep 5 --older-than 30 --confirm

# Inspect and clean up all snapshots left inside Qdrant (while backup/restore is idle)
arc container snapshot-list
arc container snapshot-cleanup --dry-run
arc container snapshot-cleanup --confirm

# Optionally limit cleanup to a collection or an exact snapshot name
arc container snapshot-cleanup --collection Claude --dry-run
arc container snapshot-cleanup --collection Claude --snapshot NAME.snapshot --dry-run
```

All five maintenance commands accept `--json` and skip automatic legacy data
migration. `backup-list` and `backup-prune` accept `--root` to override the
configured backup root. They inspect immediate child directories; backups made
with `backup --output` outside that root require selecting their parent with
`--root`, or passing the backup directory directly to `backup-verify`.

`backup-list` shows manifest dates, total artifact sizes, and included corpora,
newest first. Listing checks manifest structure and file presence but does not
hash file contents. Unfinished directories, invalid manifests, missing artifacts,
and symlinked backup directories are reported as skipped.

`arc container backup` records SHA-256 hashes and sizes for every artifact in
the manifest. `backup-verify` checks those values, validates MeiliSearch metadata
and JSONL document counts, and rejects missing files, empty Qdrant snapshots,
and unsafe artifact paths. Older backups without checksums still receive
structural checks, with a warning that corruption cannot be ruled out. Verification
does not perform a trial restore or establish database-version compatibility.
Failures return a nonzero exit code.

`backup-prune` requires `--keep N` (at least 1) and/or `--older-than DAYS` (at least
1). When both are supplied, it protects the newest N verified backups and only
deletes remaining backups older than the age cutoff. Retention is global across
the root, including Qdrant-only and MeiliSearch-only backups; it is not per corpus.
An age-only policy can remove every backup older than the cutoff. Pruning verifies
backups before selection, so corrupt backups are preserved and do not count toward
`--keep`. It reads artifact contents even during a dry run, which can take time for
large backups. Unrecognized and incomplete directories are never pruned. Actual
deletion requires `--confirm`; use `--dry-run` to inspect the selection first.

`snapshot-list` queries Qdrant directly and shows collection, snapshot name, size,
and creation time. Repeat `--collection` to filter multiple collections; omit it
to list all. Snapshot presence does not prove it is orphaned: snapshots may also
belong to an active backup, restore, or a manual operation. Run cleanup while those
operations are idle. `snapshot-cleanup` selects every snapshot in every collection
by default. Arcaneum normally removes temporary snapshots after copying them, so
leftovers from interrupted backups can be reclaimed. Cleanup also removes manually
created snapshots unless you filter the selection. Use optional `--collection` to
limit cleanup to one collection, or repeat `--snapshot` to select exact names.
If a name occurs in multiple collections, every matching snapshot is selected.
All selected collections and requested names are checked before any deletion;
`--confirm` is required to delete, and `--dry-run` only previews. JSON output includes
`deleted_snapshots` with collection/name pairs, alongside the `deleted` name list.
Both commands accept `--qdrant-url`; cleanup also accepts
`--qdrant-timeout` (default 300 seconds). Partial deletion failures report which
snapshots were deleted and return a nonzero exit code.

**Upgrading Qdrant:**

Qdrant supports upgrading its storage one minor version at a time, so
`deploy/docker-compose.yml` pins an exact image tag (overridable with
`QDRANT_IMAGE_TAG`). Qdrant stamps no server version in its storage, so arc
reads the data's version from the existing `qdrant-arcaneum` container's image.
While that container exists on an older minor version, `arc container start`
refuses to start and points at `arc container upgrade`. `arc container stop`
removes the container, so run the upgrade before stopping after an update.

`arc container upgrade` runs its Qdrant phase first:

1. Starts the data's own version if Qdrant is not already serving it, then
   records each collection's point count.
2. Snapshots every collection into a backup under the configured
   `backup.path`, with a Qdrant-only manifest.
3. For each minor version in turn (1.18.2 -> 1.19.2 -> 1.20.2, never skipping
   one): pulls the image, recreates the container, waits for every collection
   to load, and verifies the server version and point counts.

On failure it stops at that step and prints the recovery commands. A Qdrant
snapshot restores only on its own or the next minor version, so recovery
rebuilds Qdrant alone on the data's original version: remove the Qdrant
container and volume, start that version with `QDRANT_IMAGE_TAG`, run
`arc container restore <backup> --skip-meilisearch`, then run
`arc container upgrade` again.
Data already on the pinned minor version, or no Qdrant container, is a no-op.

**Upgrading MeiliSearch:**

MeiliSearch opens only data written by its exact version, so
`deploy/docker-compose.yml` pins an exact image tag. After an Arcaneum update
bumps that pin, `arc container start` refuses to start until the data is
migrated:

```bash
# Show the from/to versions and per-index document counts
arc container upgrade --dry-run

# Back up, upgrade in place with --upgrade-db, verify counts
arc container upgrade
```

`arc container upgrade` runs these steps:

1. Exports every MeiliSearch index to a JSONL backup under the configured
   `backup.path`. It starts the data's own version first if needed.
2. Pulls the new image before any downtime.
3. Restarts MeiliSearch with `MEILI_UPGRADE_DB=true` and all Docker CPUs.
4. Waits for the `upgradeDatabase` task, then verifies the server version and
   per-index document counts.
5. Restarts without the upgrade flag.

Do not stop MeiliSearch while it runs; upgrades are not atomic. On failure it
prints the recovery commands: remove the MeiliSearch volume, start, then
`arc container restore <backup>`. That rebuilds the indexes on the new version
from the backup.

Options: `--qdrant-url`, `--qdrant-timeout` (snapshot timeout, default 300
seconds), `--meilisearch-url`, `--dry-run`, `--json`. JSON output reports the
MeiliSearch phase at the top level and the Qdrant phase under `qdrant`. Set
`QDRANT_IMAGE_TAG` or `MEILI_IMAGE_TAG` to run a different image than the
pinned default.

**Data Location:**

- Qdrant (and MeiliSearch, when enabled) use Docker named volumes for persistence
- Survives container restarts
- Without `--output`, `arc container backup` creates a UTC timestamped directory
  under `backup.path` from `~/.config/arcaneum/config.yaml`, or under the XDG data
  directory when that setting is absent:

  ```yaml
  backup:
    path: /mnt/backups/arcaneum
  ```

- Relative configured backup paths are resolved from the configuration directory;
  `--output` overrides the setting and names the backup directory exactly
- `arc container backup` protects Qdrant collection snapshots and MeiliSearch
  index settings plus JSONL document exports, including Arcaneum corpus metadata
  stored there
- Run backups when indexing is idle; the command checks MeiliSearch for active
  tasks before and after export and aborts if any MeiliSearch task appears
  during the backup window
- `arc container restore` recreates same-named MeiliSearch indexes from the
  backup
- Backups do not include source files, cached embedding models, Docker images, or
  local configuration secrets

## Configuration & Cache Management

### Cache Commands

Manage embedding model cache:

```bash
# Show cache location and sizes
arc config show-cache-dir

# Clear model cache to free space
arc config clear-cache --confirm
```

**Examples:**

```bash
# Check where models are stored
arc config show-cache-dir
# Output:
#   Arcaneum directories:
#     Cache:  /Users/you/.cache/arcaneum
#     Data:   /Users/you/.local/share/arcaneum
#     Config: /Users/you/.config/arcaneum
#     Models size: 2.5 GB
#     Data size: 266.8 MB

# Clear cache if running low on disk space
arc config clear-cache --confirm
```

**Cache Location:**

- Models stored in `~/.cache/arcaneum/models/`
- Auto-downloaded on first use
- Shared across all arc commands
- ~1-2GB per model

## Diagnostics & Models

### Doctor

Verify that Arcaneum's prerequisites and services are set up correctly. Run this
first when something is not working.

```bash
arc doctor                # Check setup and prerequisites
arc doctor --verbose      # Show detailed diagnostic information
arc doctor --json         # Machine-readable output
```

**Options:**

- `--verbose`, `-v`: Show detailed diagnostic information
- `--json`: Output JSON format

### Models

List the embedding models available for `--models` / `--model` flags.

```bash
arc models list           # List available models
arc models list --json    # Machine-readable output
```

**Options:**

- `--json`: Output JSON format

See [Model Selection](#model-selection) for guidance on which model to use.

### Remote Embedding Workers

Document embedding for selected models can run on spare machines on the local
network or tailnet instead of the workstation (RDR-025). The
[Remote Embedding Workers guide](remote-embedding-workers.md) covers the
topology, setup, how work is distributed, operations and troubleshooting; this
section is the command reference. Each worker runs
`arc models serve` in a Docker container; the workstation routes **document**
embedding for configured models to them and keeps query embedding local.
Vectors match local CPU embedding, so remote and local vectors share a
collection.

Configure endpoints in `~/.config/arcaneum/config.yaml`:

```yaml
remote_embedding:
  unavailable: wait          # wait (default) | local | fail
  auto_deploy: true          # update workers running other code at run start (default)
  authkey: shared-secret     # optional; ARC_EMBED_AUTHKEY overrides
  routing:                   # defaults shown; every other model stays local
    arctic-m: remote         # sent to the pool whenever endpoints exist
    qwen3-embed: on-request  # sent only with --remote-embed
  endpoints:
    - host: dev-0            # resolved normally; also the SSH target by default
      port: 7300
      bind: tailscale        # all (default) | tailscale | an IP address
    - host: dev-1
      bind: tailscale
      models: [arctic-m]     # default: every remote/on-request model
      batch_size: {arctic-m: 64}
```

Routing applies to `arc corpus sync`, `arc corpus repair`, `arc corpus parity`
and the `arc index` commands. `--remote-embed` adds `on-request` models for one
sync or repair; `--local-embed` routes nothing. Only fastembed models with a
pinned revision can be routed (`arctic-m` is pinned). When no endpoint can
serve a routed model, `unavailable` decides: `wait` blocks and keeps probing,
`local` embeds locally, `fail` ends the run.

A run that routes models checks its workers at its start, in the background
while extraction begins: it wakes sleeping workers, probes each endpoint, and
reports each one's state once. A reachable worker whose code fingerprint
differs from the workstation's (every commit to a source checkout changes it)
is updated by a detached `arc models deploy` (`--build` from a source tree,
else the release wheel), one per endpoint, logged to
`~/.arcaneum/logs/arc-deploy-<endpoint>-<utc>-<pid>.log`. The worker rejoins
once that deploy, including its vector parity check, finishes; until then the
run follows `unavailable`. Auto-deploy skips a worker busy with other encodes,
a source tree that changed since the run started, and a fingerprint whose
auto-deploy to that endpoint already failed (a manual `arc models deploy`
clears that record). Set `auto_deploy: false`, or pass `--no-auto-deploy` to
`arc corpus sync` or `arc corpus repair`, to report the mismatch only.

```bash
arc models workers          # State, versions, fingerprint, resident model per worker
arc models workers --json   # Machine-readable output
```

`arc models workers` opens status-only connections, which never load or
switch a model. A worker whose code fingerprint differs from the workstation's
is reported as `mismatch` and is not used.

`arc models deploy` installs, upgrades and reconfigures the workers from the
workstation over SSH, so workers always run the workstation's code. It needs
key-based SSH to each worker as a user in the `docker` group, builds the image
on the worker (never published), replaces the container only after a
successful build, waits for the worker to report the new code fingerprint, and
checks vector parity (cosine ≥ 0.9999 on a fixed probe set) before the pool
uses it. Rerun it after every arcaneum upgrade on the workstation.

```bash
arc models deploy --dry-run       # Each host's current and desired state; changes nothing
arc models deploy                 # Release wheel for this arcaneum version
arc models deploy --build         # Wheel built from this source tree (development)
arc models deploy dev-1           # Only the named host(s)
arc models deploy --refresh       # Rebuild with --pull --no-cache (base image/dependency updates)
```

**Options (`deploy`):**

- `HOSTS`: Endpoints to deploy (default: every configured endpoint, one at a time)
- `--build`: Build the wheel from the source tree this arcaneum runs from
  (`uv build --wheel`); required when the workstation runs an unreleased or
  modified build
- `--wheel PATH`: Deploy a given wheel; its code fingerprint must match the
  workstation's
- `--refresh`: Rebuild the image with `docker build --pull --no-cache` and
  replace the container
- `--dry-run`: Show each host's current and desired version, fingerprint and
  action without changing anything
- `--no-verify`: Skip the vector parity check

Each worker runs as container `arcaneum-embed-<port>` (`--restart
unless-stopped`, host networking, models cached in the
`arcaneum-embed-models` volume). Deploy keeps the images for the current and
previous fingerprint. To remove a worker, run
`docker rm -f -v arcaneum-embed-<port>` and `docker image rm` on the host.

`arc models stop` stops worker containers over SSH to free their CPU and
memory, cancelling any encode in progress. Syncs mark a stopped worker down
and use the others, or follow `remote_embedding.unavailable` when none is
left. A stopped worker stays stopped, across reboots too, until
`arc models start` starts its existing container and waits until it answers.
Start neither rebuilds nor upgrades; a worker without a container, or running
code other than the workstation's, needs `arc models deploy`.

```bash
arc models stop                   # Stop every configured worker
arc models stop dev-0             # Only the named host(s)
arc models start                  # Start every stopped worker
arc models start --dry-run        # Show which workers would start; changes nothing
```

**Options (`stop`, `start`):**

- `HOSTS`: Endpoints to stop or start (default: every configured endpoint)
- `--dry-run`: Show which workers would stop or start without changing anything

`arc models serve` runs the worker itself (normally inside the container that
deploy creates):

```bash
arc models serve --bind tailscale --port 7300
arc models serve --models arctic-m --batch-size arctic-m=64
```

**Options (`serve`):**

- `--port`: TCP port (default: 7300; env `ARC_EMBED_PORT`)
- `--bind`: `all`, `tailscale` (the host's Tailscale address, waited for at
  boot), or an IP address (env `ARC_EMBED_BIND`)
- `--models`: Comma-separated models to serve (default: every revision-pinned
  model; env `ARC_EMBED_MODELS`)
- `--batch-size`: Encode batch sizes as `MODEL=N[,MODEL=N]` (env
  `ARC_EMBED_BATCH_SIZES`)
- `--idle-grace`: Seconds a resident model must be idle before another model
  may take over (default: 60)
- `--turn-length`: Seconds a busy resident model keeps the worker while another
  model waits (default: 600)
- `--idle-exit`: Exit after this many seconds with no connection or work, once
  the server has done work, so the process returns the memory its encodes used;
  a supervisor such as Docker's restart policy starts it again (default: 0,
  never; env `ARC_EMBED_IDLE_EXIT`; `arc models deploy` sets 300)
- `--cache-dir`: Model cache directory (env `ARC_EMBED_CACHE_DIR`)

The protocol uses pickle and is meant for a trusted LAN or tailnet only; never
expose a `--bind all` port beyond it.

**Options (`workers`):**

- `--json`: Output JSON format

## MCP Server

`arc mcp` serves read-only arc tools to an MCP client over stdio, for sessions
that have no shell (RDR-026). Today it serves one tool, `list_corpora`, whose
result is the same `data` that `arc corpus list --json` prints. stdout carries
only protocol messages; logs and diagnostics go to stderr. The server runs no
migration and downloads no model at start.

```bash
arc mcp                                       # Serve every corpus
arc mcp --corpus DevRef --corpus Notes        # Serve only these corpora
ARC_MCP_CORPORA=DevRef,Notes arc mcp          # The same, from the environment
arc mcp --timeout 20 --max-output-chars 8000  # Tighter per-call limits
arc mcp --corpus DevRef --print-config claude # Print a Claude Code --mcp-config JSON
arc mcp --corpus DevRef --print-config codex  # Print a codex mcp_servers.arc TOML table
```

**Options:**

- `--corpus NAME`: Serve only this corpus (repeatable). Overrides
  `ARC_MCP_CORPORA`, a comma-separated list. With neither, every corpus is served.
- `--timeout SECONDS`: Per-call timeout (default 30). A call past it fails with
  the `timeout` code.
- `--max-output-chars N`: Bound on each result's serialized `data` (default
  40000, at least 4000). A listing over it drops whole entries from the tail and
  adds `output_truncated: true` and `omitted_corpora`. An error whose
  `{code, message}` would exceed it gets a shortened message ending in
  `[truncated]`.
- `--print-config claude|codex`: Print a client config that launches this `arc`
  by absolute path, then exit without serving. `claude` prints a
  `--mcp-config` JSON document; `codex` prints an `[mcp_servers.arc]` TOML
  table followed by the same settings as `codex -c` overrides. The command is
  the running `arc` script when its shebang names an absolute interpreter; a
  script whose shebang needs PATH (a checkout's `bin/arc`) runs under the
  running Python; under `python -m` it is the running Python with
  `-m arcaneum.cli.main`. Either way a client under launchd's fixed PATH still
  finds it. The snippet's `args` carry the allowlist (from `--corpus` or
  `ARC_MCP_CORPORA`) and any non-default `--timeout` or `--max-output-chars`.

A failed call sets `isError`, carries `{code, message}` as its structured
content, and reads `<code>: <message>`. The codes are the ones `--json` errors
carry, for example `service-down` (naming Qdrant, or MeiliSearch when enabled) and `timeout`.
The [arc MCP Server guide](mcp-server.md) covers launching it from Claude Code
and codex, the allowlist, the error codes and the cite grammar.

## Store

Store agent-generated content for long-term memory. Takes a single file and
indexes it into a Qdrant collection.

For indexing existing markdown directories, use `arc index markdown` instead.

```bash
arc store notes.md --collection AgentMemory
arc store notes.md --collection AgentMemory --title "Design notes" --tags "design,api"
```

**Options:**

- `--collection`: Target collection name (**required**)
- `--model`: Embedding model (default: `arctic-m` for documents)
- `--title`: Document title
- `--category`: Document category
- `--tags`: Comma-separated tags
- `--metadata`: Additional metadata as JSON
- `--chunk-size`: Target chunk size in tokens
- `--chunk-overlap`: Overlap between chunks in tokens
- `--verbose`, `-v`: Verbose output
- `--json`: Output JSON format

```bash
# Attach structured metadata for later filtering
arc store summary.md --collection AgentMemory \
  --category research --metadata '{"source": "session-42"}'
```

## Troubleshooting

### Command Not Found

```bash
# Development mode
bin/arc --help

# After install
pip install -e .
arc --help
```

### Qdrant Connection Error

```bash
# Check if running
arc container status

# Start if needed
arc container start
```

### Corpus Stuck in `chunk_mismatch`

For a `meili` corpus, `arc corpus list` shows `chunk_mismatch` when it has a
different number of chunks in Qdrant than in MeiliSearch. Normally `arc corpus parity <name> --verify`
resolves it.

If the mismatch survives repeated parity runs, inspect the per-file detail:

```bash
arc corpus parity MyCorpus --verify --dry-run --verbose
```

Read the reported ratios:

- **Off by a small amount** — a partial or interrupted upload. `arc corpus parity
  MyCorpus --verify` repairs it by re-copying those files from Qdrant.
- **An exact multiple** (MeiliSearch is 2x or 4x Qdrant) — the file's chunks are
  duplicated *inside Qdrant itself*, usually from being indexed twice before
  chunk IDs became deterministic. Parity cannot fix this: it only reconciles the
  two systems, and here it is faithfully copying duplicated source data. Use
  `arc corpus repair`, which detects duplicated chunks and re-indexes those
  files with `--force` so the stale copies are deleted first:

  ```bash
  arc corpus repair MyCorpus --dry-run   # List the affected files
  arc corpus repair MyCorpus             # Repair them
  ```

Note that `arc corpus list` compares *totals*, so a corpus can read `synced`
while individual files still disagree in offsetting directions. Trust
`--verify` over the summary status.

### Permission Denied

```bash
chmod +x bin/arc
```

### GPU Memory Errors (MPS/CUDA)

Large embedding models can exceed GPU memory, especially on Apple Silicon (MPS):

```text
RuntimeError: MPS backend out of memory (MPS allocated: 12.25 GiB...)
```

**Solutions:**

1. The system uses adaptive batch sizes based on model size (automatic)
2. Omit `--gpu` to stay on the stable CPU default
3. When using `--gpu`, use `--embedding-batch-size 100` to reduce GPU memory usage
4. Try a smaller model (e.g., `minilm` instead of `qwen3-embed`)

See [PDF Indexing Guide](pdf-indexing.md#gpu-memory-errors-mpscuda) for model memory requirements.

## More Documentation

- [PDF Indexing Guide](pdf-indexing.md) - Detailed PDF indexing documentation
- [RDR Directory](../docs/rdr/) - Technical specifications for all features
