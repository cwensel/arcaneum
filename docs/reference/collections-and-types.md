# Collections, Corpus, and Types in Arcaneum

## Overview

Arcaneum uses a **typed collection system** to ensure PDFs and source code are properly separated and searched.

## Key Concepts

### Collection

**Definition:** A typed vector database in Qdrant for semantic search

**Characteristics:**

- Stores embeddings and metadata
- **Must be typed** (pdf or code)
- Single search system (Qdrant only)
- Names are flexible, but types are enforced

**Creation:**

```bash
# PDF collection
arc collection create docs --model qwen3-embed --type pdf

# Source code collection
arc collection create code --model jina-code --type code

# Names can be anything, but type is required
arc collection create my-work-docs --model qwen3-embed --type pdf
arc collection create personal-code --model jina-code --type code
```

### Corpus (RDR-009)

**Definition:** A unified searchable dataset serving semantic and full-text
search. By default both live in one Qdrant collection (vectors plus a BM25 text
index); a corpus with text backend `meili` keeps its full-text index in
MeiliSearch instead (optional, see
[Optional MeiliSearch](../guides/cli-reference.md#optional-meilisearch))

**Characteristics:**

- Qdrant (semantic and, by default, full-text); MeiliSearch full-text only for `meili` corpora
- **Inherits type** from underlying collection
- Same name used for the corpus in every system it uses
- Enables hybrid search workflows

**Creation:**

```bash
# Creates a Qdrant collection with a text index (default text backend: qdrant)
arc corpus create docs --type pdf
# └─> Qdrant collection 'docs' (type=pdf)

# With text backend meili (optional), also creates a MeiliSearch index
arc corpus create code --type code --text-backend meili
# ├─> Qdrant collection 'code' (type=code)
# └─> MeiliSearch index 'code'
```

## Type System

### Collection Types

| Type   | Content                     | Commands       |
| ------ | --------------------------- | -------------- |
| `pdf`  | PDF documents, scanned docs | `index pdf`    |
| `code` | Source code (15+ languages) | `index code`   |

### Type Enforcement

**At Creation:**

```bash
arc collection create docs --model qwen3-embed --type pdf
# Stores: {"collection_type": "pdf", ...}
```

**At Indexing:**

```bash
# ✓ Valid: type matches
arc index pdf ~/docs --collection docs
arc index code ~/projects --collection code

# ✗ Invalid: type mismatch
arc index pdf ~/docs --collection code
# Error: Collection 'code' is type 'code', cannot index PDFs

arc index code ~/projects --collection docs
# Error: Collection 'docs' is type 'pdf', cannot index code code
```

### Metadata Schema

**Collection-Level Metadata** (stored in Qdrant):

```python
{
    "collection_type": "pdf",  # or "code" - ENFORCED
    "model": "qwen3-embed",
    "created_at": "2025-10-27",
    "created_by": "arcaneum",
}
```

**Point-Level Metadata** (each chunk):

```python
{
    "store_type": "pdf",  # or "source-code" - DESCRIPTIVE
    "filename": "document.pdf",
    "file_path": "/path/to/file",
    # ... plus type-specific fields
}
```

**Key Difference:**

- `collection_type`: Collection-level, **enforces** what can be indexed
- `store_type`: Point-level, **describes** what was indexed

## Relationship Diagram

```text
┌─────────────────────────────────────────────────────────┐
│                   COLLECTION (typed)                     │
│  ┌────────────────────────────────────────────────────┐ │
│  │ Collection Metadata                                 │ │
│  │ - collection_type: "pdf" or "code" (ENFORCED)      │ │
│  │ - model: "qwen3-embed"                             │ │
│  │ - created_at: "2025-10-27"                         │ │
│  └────────────────────────────────────────────────────┘ │
│                                                          │
│  ┌────────────────────────────────────────────────────┐ │
│  │ Points (chunks)                                     │ │
│  │ - store_type: "pdf" or "source-code" (DESCRIBES)   │ │
│  │ - embeddings (vectors)                             │ │
│  │ - content metadata                                 │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                CORPUS (typed)                            │
│  ┌────────────────────────────────────────────────────┐ │
│  │ Qdrant Collection (semantic search)                │ │
│  │ - collection_type enforced                         │ │
│  │ - embeddings for similarity                        │ │
│  └────────────────────────────────────────────────────┘ │
│                          +                              │
│  ┌────────────────────────────────────────────────────┐ │
│  │ Text index (full-text search)                      │ │
│  │ - Qdrant BM25 index by default                     │ │
│  │ - or a MeiliSearch index (optional, meili corpus)  │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

## Usage Patterns

### Pattern 1: Simple Semantic Search (Collection Only)

```bash
# Create typed collection
arc collection create code --model jina-code --type code

# Index source code
arc index code ~/projects --collection code

# Search (RDR-007)
arc search semantic "authentication" --corpus code
```

**Use when:** You only need semantic similarity search

### Pattern 2: Hybrid Search (Corpus)

```bash
# Create typed corpus (Qdrant collection with a text index)
arc corpus create code --type code

# Sync directory (indexes semantic and full-text)
arc corpus sync code ~/projects

# Sync multiple directories
arc corpus sync code ~/projects ~/libs ~/third-party

# Semantic search (Qdrant)
arc search "authentication" --collection code

# Full-text search
arc search text "def authenticate" --corpus code
```

**Use when:** You need both semantic similarity AND exact phrase matching

## Examples

### Separate Collections for Different Content

```bash
# Personal documents (PDFs)
arc collection create personal-docs --model qwen3-embed --type pdf
arc index pdf ~/Documents --collection personal-docs

# Work documents (PDFs)
arc collection create work-docs --model bge --type pdf
arc index pdf ~/Work/PDFs --collection work-docs

# Personal code
arc collection create personal-code --model jina-code --type code
arc index code ~/Code --collection personal-code

# Work code
arc collection create work-code --model jina-code --type code
arc index code ~/Work/Projects --collection work-code
```

### Multi-Branch Code Collections

```bash
# Single collection can have multiple branches
arc collection create my-app --model jina-code --type code

# Index main branch
cd ~/my-app
git checkout main
arc index code ~/my-app --collection my-app
# Stores: my-app#main

# Index feature branch
git checkout feature-auth
arc index code ~/my-app --collection my-app
# Stores: my-app#feature-auth

# Both branches coexist in same collection
# Query by branch using git_project_identifier filter
```

## Validation Examples

### Successful Operations

```bash
✓ arc collection create docs --model qwen3-embed --type pdf
✓ arc index pdf ~/documents --collection docs
✓ arc collection create code --model jina-code --type code
✓ arc index code ~/projects --collection code
```

### Type Mismatch Errors

```bash
# Create PDF collection
$ arc collection create docs --model qwen3-embed --type pdf

# Try to index code into it
$ arc index code ~/projects --collection docs
❌ Error: Collection 'docs' is type 'pdf', cannot index code code content.
   Create a new collection with --type code.

# Create code collection
$ arc collection create code --model jina-code --type code

# Try to index PDFs into it
$ arc index pdf ~/documents --collection code
❌ Error: Collection 'code' is type 'code', cannot index pdf content.
   Create a new collection with --type pdf.
```

### Untyped Collections (Backward Compatibility)

```bash
# Old collection without type
$ arc collection create old-collection --model qwen3-embed
# (no --type flag used)

# First index operation succeeds with warning
$ arc index code ~/projects --collection old-collection
⚠️  Warning: Collection 'old-collection' has no type. Allowing code indexing.
    Consider recreating with --type flag.
✓ Indexed successfully

# Subsequent operations continue to work
# But best practice: recreate with type
```

## Best Practices

1. **Always specify --type** when creating collections
2. **Use separate collections** for PDFs and code
3. **Name collections clearly**: `docs`, `code`, `work-docs`, `my-code`
4. **Check collection info** before indexing: `arc collection info <name>`
5. **Use corpus** for hybrid search, **collection** for semantic-only

## Terminology Summary

| Term | Meaning | Example |
| ------ | --------- | --------- |
| **Collection** | Typed Qdrant vector database | `arc collection create code --type code` |
| **Corpus** | Semantic + full-text (Qdrant; optional MeiliSearch text) | `arc corpus create docs --type pdf` |
| **Collection Type** | Enforced at creation (pdf/code) | `--type code` |
| **Store Type** | Metadata describing indexed content | `store_type: "source-code"` |
| **Collection Name** | User-chosen name (flexible) | `docs`, `code`, `my-work` |

## See Also

- **RDR-003**: Collection creation and management
- **RDR-004**: PDF indexing
- **RDR-005**: Source code indexing
- **RDR-009**: Corpus (dual indexing) workflow (historical)
- **[Moving to Qdrant-only text search](../guides/qdrant-only-text.md)**
- **[Source Code Indexing Testing](../testing/source-code-indexing.md)**: Testing guide
