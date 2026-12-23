<!--
  ~ Copyright 2026 Intel Corporation
  ~
  ~ Licensed under the Apache License, Version 2.0 (the "License");
  ~ you may not use this file except in compliance with the License.
  ~ You may obtain a copy of the License at
  ~
  ~     http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing, software
  ~ distributed under the License is distributed on an "AS IS" BASIS,
  ~ WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  ~ See the License for the specific language governing permissions and
  ~ limitations under the License.
-->

# SVS C API Design

> Looking for build/consume instructions or a quick-start example? See
> [../README.md](../README.md). This document focuses on the design rationale,
> conventions, and the full API reference.

## Table of Contents

- [Overview](#overview)
  - [Design Goals](#design-goals)
- [Architecture Overview](#architecture-overview)
- [Error Handling Strategy](#error-handling-strategy)
  - [Return Values](#return-values)
  - [Detailed Error Information](#detailed-error-information)
  - [Error Codes](#error-codes)
  - [Best Practices](#best-practices)
- [Naming Conventions](#naming-conventions)
  - [Prefixes](#prefixes)
  - [Type Suffixes](#type-suffixes)
  - [Function Naming Pattern](#function-naming-pattern)
  - [Examples by Category](#examples-by-category)
- [Core Components](#core-components)
  - [1. Index](#1-index)
  - [2. Index Builder](#2-index-builder)
  - [3. Algorithm Configuration](#3-algorithm-configuration)
  - [4. Storage Configuration](#4-storage-configuration)
  - [5. Thread Pool Configuration](#5-thread-pool-configuration)
  - [6. Allocator Configuration](#6-allocator-configuration)
  - [7. Search Parameters](#7-search-parameters)
  - [8. ID Filter (optional)](#8-id-filter-optional)
  - [9. Stream Interface](#9-stream-interface)
- [API Overview](#api-overview)
  - [Headers](#headers)
  - [Types](#types)
  - [Function groups](#function-groups)
  - [Conventions](#conventions)
- [Next Steps](#next-steps)

## Overview

This document describes the design proposal for the Scalable Vector Search (SVS) C API. The API provides a C interface to SVS's vector similarity search capabilities, enabling integration with C applications and other languages that support C FFI (Foreign Function Interface).

### Design Goals

The SVS C API is designed with the following principles:

1. **Simplicity** - Provide a minimal, intuitive set of operations to create and use vector search indices
2. **Flexibility** - Allow fine-grained control over:
   - Index building parameters (graph degree, window sizes, etc.)
   - Memory allocation strategies (simple, hugepage, custom)
   - Thread pool configuration (native, OpenMP, custom)
   - Vector storage formats (simple, compressed, quantized)
   - Search parameters and filters
   - Logging system
3. **Safety** - Comprehensive error handling with detailed error messages
4. **Portability** - Standard C interface that works across platforms and languages

## Architecture Overview

The API is built around a builder pattern with the following core abstractions:

```
┌─────────────────┐
│ Index Builder   │  Configure index parameters
│  - Algorithm    │
│  - Storage      │
│  - Threadpool   │
└────────┬────────┘
         │ build()
         ↓
┌─────────────────┐
│ Index           │  Perform searches
│  - search()     │  with optional search params
└─────────────────┘
         │
         ├─ Search Params (optional)
         └─ Search Results
```

## Error Handling Strategy

The API uses a dual approach for error reporting: return codes and optional detailed error information.

### Return Values

- Functions returning handles return `NULL` on failure
- Functions returning booleans return `false` on failure
- All functions accept an optional `svs_error_h` parameter for detailed diagnostics

### Detailed Error Information

For comprehensive error diagnostics, create an error handle and pass it to API calls:

```c
// Create error handle
svs_error_h err = svs_error_create();

// Use in API calls (last parameter, can be NULL)
svs_algorithm_h algo = svs_algorithm_create_vamana(
    64,      // graph_degree
    128,     // build_window_size
    128,     // search_window_size
    err      // optional error handle (can be NULL)
);

if (algo == NULL) {
    // Check error status
    if (!svs_error_ok(err)) {
        // Query error details
        svs_error_code_t code = svs_error_get_code(err);
        const char* msg = svs_error_get_message(err);
        fprintf(stderr, "Error [%d]: %s\n", code, msg);
    }
}

// Error handle can be reused across multiple calls
svs_storage_h storage = svs_storage_create_simple(SVS_DATA_TYPE_FLOAT32, err);

// Free error handle when done
svs_error_free(err);
```

### Error Codes

```c
enum svs_error_code {
    SVS_OK = 0,                       // Success
    SVS_ERROR_GENERIC = 1,            // Generic/unspecified error
    SVS_ERROR_INVALID_ARGUMENT = 2,   // Invalid function parameter
    SVS_ERROR_OUT_OF_MEMORY = 3,      // Memory allocation failed
    SVS_ERROR_NOT_IMPLEMENTED = 5,    // Feature not yet available
    SVS_ERROR_UNSUPPORTED_HW = 6,     // Hardware doesn't support required features
    SVS_ERROR_RUNTIME = 7,            // Runtime error during operation
    SVS_ERROR_INVALID_OPERATION = 8,  // Operation not valid in the current state
    SVS_ERROR_CANCELLED = 9,          // Search stopped at the request of the caller
    SVS_ERROR_FILTER_TOO_STRICT = 10, // Search stopped: ID filter passed fewer IDs than
                                      // its filter_rate estimate; results are partial
    SVS_ERROR_UNKNOWN = 1000          // Unknown/unexpected error
};
```

User-provided callbacks (custom thread pool, ID filter) can report failures back to
the library by calling `svs_error_set()` on the `out_err` handle they receive.

### Best Practices

1. **Always check return values** - Test for `NULL` or `false` before using results
2. **Use error handles during development** - Provides detailed diagnostics and error messages
3. **Reuse error handles** - Single handle can be reused across multiple API calls
4. **Free all resources** - Always call appropriate `_free()` functions to prevent leaks
5. **Pass NULL for optional parameters** - Error handle and search params can be `NULL` if not needed
6. **Check `svs_error_ok()`** - Use this helper to check if operation succeeded

## Naming Conventions

Consistent naming improves API discoverability and reduces cognitive load.

### Prefixes

- `svs_` - All functions and types
- `SVS_` - Macros and constants

### Type Suffixes

| Suffix | Meaning | Example |
|--------|---------|----------|
| `_t` | Value type (enum, struct) | `svs_distance_metric_t`, `svs_error_code_t` |
| `_h` | Handle (opaque pointer) | `svs_index_h`, `svs_algorithm_h` |
| `_i` | Interface pointer type | `svs_threadpool_i`, `svs_id_filter_i` |

### Function Naming Pattern

```
svs_<object>[_<specialization>]_<operation>[_<specialization>]
```

The `<specialization>` qualifier sits next to the noun it modifies, so exactly
one of the two optional slots is used per name:

- **Leading form** — `svs_<object>_<specialization>_<operation>` when the
  operation acts on an object that is *already* of that specialization
  (e.g. `svs_algorithm_vamana_set_alpha` sets `alpha` on a Vamana algorithm;
  `svs_index_dynamic_add_points` adds points to a dynamic index).
- **Trailing form** — `svs_<object>_<operation>_<specialization>` when the
  operation *produces* or *targets* that specialization
  (e.g. `svs_algorithm_create_vamana` creates a Vamana algorithm;
  `svs_index_build_dynamic` builds a dynamic index).

When both specializations apply (e.g. a save or load variant), `_stream` and
`_stream_dynamic` are stacked at the end: `svs_index_save_stream`,
`svs_index_load_stream_dynamic`.

**Examples:**

| Function | Breakdown | Description |
|----------|-----------|-------------|
| `svs_index_search_topk()` | `svs` + `index` + `search_topk` | TopK index search (with optional ID filter) |
| `svs_index_search_range()` | `svs` + `index` + `search_range` | Range index search (with optional ID filter) |
| `svs_algorithm_create_vamana()` | `svs` + `algorithm` + `create` + `vamana` | Create a Vamana algorithm configuration |
| `svs_algorithm_vamana_set_alpha()` | `svs` + `algorithm` + `vamana` + `set_alpha` | Set `alpha` on a Vamana algorithm |
| `svs_storage_create_lvq()` | `svs` + `storage` + `create` + `lvq` | Create LVQ storage configuration |
| `svs_index_build_dynamic()` | `svs` + `index` + `build` + `dynamic` | Build a dynamic index |
| `svs_index_dynamic_add_points()` | `svs` + `index` + `dynamic` + `add_points` | Add points to a dynamic index |
| `svs_index_builder_set_threadpool()` | `svs` + `index_builder` + `set_threadpool` | Configure builder thread pool |
| `svs_index_save_stream()` | `svs` + `index` + `save` + `stream` | Save index to a caller-supplied stream |
| `svs_index_load_stream_dynamic()` | `svs` + `index` + `load` + `stream_dynamic` | Load a dynamic index from a stream |

### Examples by Category

```c
// Handles (opaque pointers)
typedef struct svs_index* svs_index_h;
typedef struct svs_algorithm* svs_algorithm_h;
typedef struct svs_storage* svs_storage_h;

// Value types
typedef enum svs_distance_metric svs_distance_metric_t;
typedef enum svs_error_code svs_error_code_t;

// Interface pointer types
typedef struct svs_threadpool_interface* svs_threadpool_i;
typedef struct svs_id_filter_interface*  svs_id_filter_i;
typedef struct svs_stream_interface* svs_stream_i;
```

## Core Components

### 1. Index

The main search structure providing vector similarity search operations.

**Current Capabilities:**
- **TopK Search** - Find the k nearest neighbors for query vectors
- **Filtered TopK Search** - Optional caller-provided ID filter applied during topk search
- **Range Search** - Find all neighbors closer than a distance (or similarity)
  threshold, with an optional ID filter
- Configurable search parameters (window size, etc.)
- Multiple distance metrics (Euclidean, Cosine, Dot Product)
- **Persistence** - Save an index to disk and reload it later
- **Introspection** - Query total memory usage and per-component breakdown
- **Dynamic Updates** *(dynamic index only)* - Add / delete points, consolidate, compact

**Requirements:**
- Built from a non-empty dataset using Index Builder, or loaded from disk
- A static index is immutable after creation; a dynamic index additionally supports
  add/delete/consolidate/compact operations

**Dynamic Index Parameters:**

The `_ex` variants of the dynamic functions (`svs_index_build_dynamic_ex`,
`svs_index_load_dynamic_ex`, `svs_index_load_stream_dynamic_ex`,
`svs_index_convert_dynamic_ex`,
`svs_index_builder_estimate_memory_dynamic_ex`,
`svs_index_builder_estimate_search_memory_dynamic_ex`) take a versioned
`const svs_dynamic_index_params_t*` instead of a bare `blocksize_bytes` argument.
Initialize it with `SVS_INIT_DYNAMIC_INDEX_PARAMS()`, or pass `NULL` to use the defaults
(`blocksize_bytes = 0`, `blocksize_elements = 0`, `sync_kind = SVS_SYNC_KIND_NONE`).
Invalid parameters are rejected with `SVS_ERROR_INVALID_ARGUMENT`; unlike the legacy
`blocksize_bytes` arguments, block sizes are not rounded down to a power of two.

| Field | Description |
|-------|-------------|
| `blocksize_bytes` | Bytes per block; `0` selects the default, otherwise must be a power of two |
| `blocksize_elements` | Vectors (graph nodes) per block; `0` leaves it unset, otherwise must be a power of two and takes precedence over `blocksize_bytes` |
| `sync_kind` | `uint32_t` holding a `svs_sync_kind_t` value: internal synchronization of the dynamic index handle (see below) |

| `svs_sync_kind_t` | Behavior |
|-----------------|----------|
| `SVS_SYNC_KIND_NONE` | No internal synchronization (default); the caller must serialize access |
| `SVS_SYNC_KIND_GLOBAL` | Index-wide reader/writer lock: read-only operations (search, `has_id`, `get_distance`, reconstruct, `get_size`, `get_num_threads`, `get_search_params`, memory queries, use as a conversion source) run concurrently; mutating operations (add/delete points, consolidate, compact, save, `set_num_threads`) are exclusive |
| `SVS_SYNC_KIND_FINE_GRAIN` | Backed by the concurrent Vamana index, which synchronizes updates itself: read-only operations and add/delete points, consolidate, compact all take a shared lock and run in parallel (compact still waits inside the index). Save takes the shared lock too: it runs alongside searches and makes writers wait. `set_num_threads`, memory queries and use as a conversion source are exclusive |

Synchronization limits:
- `svs_index_free()` must not run concurrently with any other call on the same handle.
- Each thread must use its own `svs_search_results_t` and `svs_error_h`.
- The `svs_sync_kind` contract lists the lock mode for each operation and describes
  writer admission. [C API header](../include/svs/c/svs_c.h)
- With `SVS_SYNC_KIND_FINE_GRAIN`, add/delete counts and the index size are a snapshot
  and may be affected by concurrent updates.
- With `SVS_SYNC_KIND_FINE_GRAIN`, TopK search, range search, add points and delete
  points accept one query, vector or ID per call; larger batches fail with
  `SVS_ERROR_NOT_IMPLEMENTED`.
- The concurrent index keeps a reverse-edge list per node; its memory is reported (and
  estimated, when `sync_kind` is passed to
  `svs_index_builder_estimate_memory_dynamic_ex`) as part of `graph_bytes`.
- Conversion (`svs_index_convert_dynamic_ex`) works between any sync kinds; deleted but
  not yet consolidated vectors are not copied.
- The sync kind is not persisted by `svs_index_save()`; pass it again on load. Query it
  with `svs_index_dynamic_get_sync_kind()`.

```c
svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
params.blocksize_elements = 1024;
params.sync_kind = SVS_SYNC_KIND_GLOBAL;

svs_index_h index = svs_index_build_dynamic_ex(
    builder, data, /*ids=*/NULL, num_vectors, &params, err
);
```

**Future Extensions:**
- Additional algorithms (IVF)

### 2. Index Builder

Configures and creates index instances using the builder pattern.

**Required Parameters:**
- Algorithm configuration handle
- Vector dimensions  
- Distance metric (Euclidean, Cosine, Dot Product)

**Optional Configuration:**
- Storage format (default: Simple FP32)
- Thread pool kind and size (default: native with hardware concurrency)
- Custom thread pool interface (for advanced use cases)
- Allocator kind (default, simple, huge-page) or a custom allocator interface

**Memory Estimation (pre-build):**

The builder can estimate memory consumption before an index is built, so callers can
plan capacity up front:
- `svs_index_builder_estimate_memory` / `svs_index_builder_estimate_memory_dynamic` —
  estimate the index footprint (graph / data / metadata) into a
  `svs_memory_breakdown_t` for a given vector count. The dynamic variant also accounts
  for the block size; `svs_index_builder_get_default_blocksize_bytes` returns the
  default block size (`blocksize_bytes = 0` selects it).
  `svs_index_builder_estimate_memory_dynamic_ex` takes the block size from
  `svs_dynamic_index_params_t` instead, including `blocksize_elements`, and accounts
  for the reverse edges of the `SVS_SYNC_KIND_FINE_GRAIN` index.
- `svs_index_builder_estimate_search_memory` /
  `svs_index_builder_estimate_search_memory_dynamic` /
  `svs_index_builder_estimate_search_memory_dynamic_ex` — estimate the scratch memory a
  search would use for a given query count, neighbor count, search parameters, and
  optional ID filter (a non-zero `filter_rate` is factored into the estimate).

Estimates are approximate and currently supported for the Vamana algorithm; a builder
with another algorithm fails them with `SVS_ERROR_NOT_IMPLEMENTED`.

### 3. Algorithm Configuration

Defines the search algorithm and its parameters.

**Current Support:**
- **Vamana** - Graph-based approximate nearest neighbor search
  - Graph degree (connectivity)
  - Build window size (construction search budget)
  - Default search window size
  - Alpha parameter (pruning threshold)
  - Search history mode
- **Flat** - Exhaustive brute-force search, static index only
  - Default data and query batch sizes of a search

A function that an algorithm does not support fails with `SVS_ERROR_NOT_IMPLEMENTED`;
`svs_algorithm_create_flat()` lists what a Flat index supports.

**Future Support:**
- **IVF** - Inverted file with clustering

### 4. Storage Configuration

Defines how vectors are stored in memory, supporting various compression schemes.

| Storage Type | Configuration Options | Description |
|--------------|----------------------|-------------|
| **Simple** | FP32, FP16, INT8, UINT8, INT4, UINT4 | Uncompressed storage |
| **SQ** | INT8, UINT8 | Scalar quantization |
| **LVQ** | Primary: INT4/UINT4/INT8/UINT8<br>Residual: VOID/INT4/UINT4/INT8/UINT8 | Locally-adaptive vector quantization |
| **LeanVec** | Dimensions<br>Primary: data type<br>Secondary: data type<br>Optional pre-trained matrices | LeanVec dimensionality reduced storage; matrices computed via PCA at build time, or trained up front (in-distribution or out-of-distribution) |

**Example:**
```c
// Simple FP32 storage (default)
svs_storage_h storage = svs_storage_create_simple(SVS_DATA_TYPE_FLOAT32, err);

// LVQ with 8-bit primary and 4-bit residual
svs_storage_h storage = svs_storage_create_lvq(
    SVS_DATA_TYPE_UINT8, SVS_DATA_TYPE_UINT4, err
);

// LeanVec with 128 dimensions; reduction matrices are computed from the
// dataset (PCA) at build time
svs_storage_h storage = svs_storage_create_leanvec(
    128, SVS_DATA_TYPE_FLOAT16, SVS_DATA_TYPE_INT8, err
);

// LeanVec from matrices trained up front. Passing training queries learns
// out-of-distribution (OOD) matrices; passing 0/NULL learns in-distribution
// (PCA) matrices. The builder must already be configured with the correct
// dimension and thread pool. The storage's LeanVec dimensions come from the
// training data.
svs_leanvec_training_data_h td = svs_leanvec_training_data_build(
    builder, 128, num_vectors, x, num_queries, x_q, err
);
svs_storage_h storage = svs_storage_create_leanvec_trained(
    td, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, err
);
// The storage holds its own reference to the matrices.
svs_leanvec_training_data_free(td);

// Scalar quantization
svs_storage_h storage = svs_storage_create_sq(SVS_DATA_TYPE_INT8, err);
```

### 5. Thread Pool Configuration

Controls parallelization strategy for index operations.

| Type | Configuration | Use Case |
|------|---------------|----------|
| **Native** | Thread count | Default SVS thread pool (recommended) |
| **OpenMP** | Thread count | Integration with OpenMP applications; requires a build with OpenMP support, otherwise `SVS_ERROR_NOT_IMPLEMENTED` |
| **Single Thread** | No parallelization | Debugging or minimal overhead |
| **Custom** | User-defined interface | Custom scheduling/work-stealing |

**Custom Interface:**

The custom thread pool interface is split into a versioned operations table and an
instance structure that carries an opaque `self` pointer. Ops tables must always be
initialised through the provided `SVS_INIT_THREADPOOL_OPS()` macro so that the
`version` and `struct_size` fields are populated correctly for forward compatibility.

```c
struct svs_threadpool_interface_ops {
    uint32_t version;      // Set by SVS_INIT_THREADPOOL_OPS
    size_t struct_size;    // Set by SVS_INIT_THREADPOOL_OPS
    size_t (*size)(void* self);
    bool (*parallel_for)(
        void* self,
        void (*func)(void* svs_param, size_t i),
        void* svs_param,       // SVS state
        size_t n,              // Number of tasks
        svs_error_h out_err    // Set via svs_error_set() to abort execution
    );
};

struct svs_threadpool_interface {
    struct svs_threadpool_interface_ops* ops;
    void* self;                // User-defined state
};

// Handy typedef used by the API surface
typedef struct svs_threadpool_interface* svs_threadpool_i;

// Initialisation macros
static svs_threadpool_ops_t my_ops =
    SVS_INIT_THREADPOOL_OPS(my_size_func, my_parallel_for_func);
static svs_threadpool_t my_pool = SVS_MAKE_INTERFACE(NULL, my_ops);
```

### 6. Allocator Configuration

Controls how the builder allocates memory for the index it produces (graph, vector
data, and metadata).

| Kind | Description |
|------|-------------|
| **Default** | Library-chosen default allocator |
| **Simple** | Standard heap allocation |
| **Huge Page** | Backs large allocations with huge pages when available |
| **Custom** | User-defined allocate / deallocate callbacks |

Select a built-in kind with `svs_index_builder_set_allocator()`, or supply a custom
allocator with `svs_index_builder_set_allocator_custom()`. Like the thread pool, the
custom allocator is a versioned operations table plus an opaque `self` pointer,
initialised through `SVS_INIT_ALLOCATOR_OPS()`.

```c
struct svs_allocator_interface_ops {
    uint32_t version;      // Set by SVS_INIT_ALLOCATOR_OPS
    size_t struct_size;    // Set by SVS_INIT_ALLOCATOR_OPS
    void* (*allocate)(
        void* self,
        size_t size,           // Bytes to allocate
        size_t alignment,      // Required alignment in bytes
        svs_error_h out_err    // Set via svs_error_set() to report failure
    );
    void (*deallocate)(
        void* self,
        void* ptr,             // Memory previously returned by allocate()
        size_t size,           // Same size passed to allocate()
        size_t alignment       // Same alignment passed to allocate()
    );
};

struct svs_allocator_interface {
    struct svs_allocator_interface_ops* ops;
    void* self;                // User-defined state
};

// Handy typedef used by the API surface
typedef struct svs_allocator_interface* svs_allocator_i;

// Initialisation macros
static svs_allocator_ops_t my_ops =
    SVS_INIT_ALLOCATOR_OPS(my_allocate_func, my_deallocate_func);
static svs_allocator_t my_alloc = SVS_MAKE_INTERFACE(user_state, my_ops);
```

The builder copies the interface struct and its ops table by value, but the object
referenced by `self` is not copied and must outlive the builder and every index built
or loaded with it. The allocator implementation must be thread-safe.

### 7. Search Parameters

Configures runtime search behavior (algorithm-specific).

**Vamana Search Parameters:**
- **Search window size** - Controls search accuracy vs. speed tradeoff
  - Larger values: more accurate but slower
  - Smaller values: faster but less accurate
  - Typically 50-200 for good recall

**Flat Search Parameters:**
- **Data batch size** and **query batch size** - How the scan is split among the
  threads; they change the speed of a search, not its results. 0 leaves the choice to
  the library.

Search parameters belong to one algorithm: a search with parameters created for another
algorithm than the one of the index fails with `SVS_ERROR_INVALID_ARGUMENT`.

**Usage:**
```c
svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();

// Use custom search parameters
svs_search_params_h params = svs_search_params_create_vamana(100, err);
svs_index_search_topk(
    index, queries, num_queries, k, &results, params, /*id_filter=*/NULL, err
);
svs_search_params_free(params);

// Or use defaults from algorithm configuration (search_params = NULL)
svs_index_search_topk(
    index, queries, num_queries, k, &results, NULL, NULL, err
);

// A Flat index takes Flat search parameters
svs_search_params_h flat_params = svs_search_params_create_flat(
    /*data_batch_size=*/0, /*query_batch_size=*/0, err
);
svs_index_search_topk(
    flat_index, queries, num_queries, k, &results, flat_params, NULL, err
);
svs_search_params_free(flat_params);

// Range search: rows have a variable length, read them with svs_search_results_row()
svs_index_search_range(
    index, queries, num_queries, radius, /*max_results=*/0, &results, NULL, NULL, err
);
for (size_t q = 0; q < results.num_queries; ++q) {
    const size_t* ids;
    const float* dists;
    size_t count;
    svs_search_results_row(&results, q, &ids, &dists, &count);
}

svs_search_results_free(&results);
```

**Range search radius** is in the units of the index metric and is exclusive: Euclidean
returns distances (squared L2) below `radius`, Dot Product and Cosine return
similarities above it, and a neighbor at exactly `radius` is not returned. The radius
must be greater than 0 for every metric, otherwise the call fails with
`SVS_ERROR_INVALID_ARGUMENT`; similarity thresholds of zero and below are therefore not
available. Each row is ordered from closest to farthest.

**Range search effort and result count** are set separately. The search window size of
the search parameters sets the effort, as in topk search: the search goes on past the
window for as long as it finds neighbors within the radius. A non-zero `max_results`
keeps at most that many of the closest in-range neighbors found per query; reaching the
limit is a successful search. The search buffer capacity of the search parameters is not
used. The result count is not known in advance, so caller-owned buffers
(`SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS()`) that turn out too small fail the call with
`SVS_ERROR_INVALID_ARGUMENT` and leave the results unchanged; with `max_results` set,
`num_queries * max_results` results always suffice.

**Cancelling a search.** A cancel interface set on the search parameters with
`svs_search_params_set_cancel()` lets the caller stop `svs_index_search_topk()` and
`svs_index_search_range()`; that function documents when the interface is polled.

```c
static bool my_is_cancelled(void* self) { return atomic_load((atomic_bool*)self); }

static svs_cancel_ops_t my_cancel_ops = SVS_INIT_CANCEL_OPS(my_is_cancelled);
svs_cancel_t cancel = SVS_MAKE_INTERFACE(&stop_flag, my_cancel_ops);
svs_search_params_set_cancel(params, &cancel, err);
```

A search cut short fails, and its results are valid:

| Cut short by | Error code | Rows |
|---|---|---|
| the cancel interface, during the search | `SVS_ERROR_CANCELLED` | neighbors found so far; empty for a Flat index |
| the cancel interface, already set at call start | `SVS_ERROR_CANCELLED` | empty, nothing searched |
| the filter hit rate, during the search | `SVS_ERROR_FILTER_TOO_STRICT` | neighbors found so far |

If both stop a search, `SVS_ERROR_CANCELLED` is reported. An invalid call reports its own
error, even when the cancel interface already returns true. The filter hit rate is
described in [ID Filter](#8-id-filter-optional).

### 8. ID Filter (optional)

A caller-supplied ID filter can be passed to `svs_index_search_topk()` or
`svs_index_search_range()` to restrict
results to a subset of vector IDs. Like the thread pool, the filter is a versioned
ops table plus an opaque `self` pointer.

```c
struct svs_id_filter_interface_ops {
    uint32_t version;
    size_t struct_size;
    bool (*is_member)(void* self, size_t id);
    float (*filter_rate)(void* self); // Optional selectivity hint, or NULL / 0.0
};

struct svs_id_filter_interface {
    struct svs_id_filter_interface_ops* ops;
    void* self;
};
typedef struct svs_id_filter_interface* svs_id_filter_i;

static svs_id_filter_ops_t my_filter_ops =
    SVS_INIT_ID_FILTER_OPS(my_is_member, my_filter_rate);
static svs_id_filter_t my_filter = SVS_MAKE_INTERFACE(user_state, my_filter_ops);
```

Both searches apply the filter inside the index's graph search and return the neighbors
they find; a topk search may return fewer than `k`.

A non-zero `filter_rate` is the lowest hit rate at which the caller wants a graph
search: below it, a greedy search with the filter would run too long, and an exhaustive
search over the IDs that pass the filter is the better choice. The search checks the
observed hit rate against it, on the IDs the search asks the filter about, counted over
all queries of the call. The hit rate is judged once the filter was asked `max(k, 200, 1 / filter_rate)`
times for each query searched at a time (`max_results` in place of `k` for a range
search, 0 without a limit): enough to fill a row and to tell the hit rate from chance. If
the observed hit rate is lower than the reported estimate, the search stops and fails
with `SVS_ERROR_FILTER_TOO_STRICT`. The results are valid and hold, per query, the
neighbors found so far. A search that ends before the hit rate is judged did not run
long, and succeeds.

A filter that passes far fewer IDs than its estimate is only found out during the
search, after that number of checks. To skip a search that would fail, check the
estimate first: pass a random choice of `max(200, 1 / filter_rate)` IDs from
`svs_index_get_all_ids()` to the inline helper `svs_id_filter_hit_rate_sufficient()`:

```c
size_t size = 0;
svs_index_get_size(index, &size, err);
size_t* ids = malloc(size * sizeof(size_t));
svs_index_get_all_ids(index, ids, size, &size, err);
// ... pick `n` of them at random into `sample` ...
if (!svs_id_filter_hit_rate_sufficient(&my_filter, sample, n)) {
    // The filter is too strict for a graph search: search exhaustively instead.
}
free(ids);
```

The observed hit rate is compared with `filter_rate` as it is, so `filter_rate` should be
a lower bound of the hit rate expected, not its exact value.

### 9. Stream Interface

Enables caller-supplied byte streams for index save and load operations, eliminating
the need for intermediate disk storage. Like the thread pool and allocator, the stream
interface is a versioned ops table plus an opaque `self` pointer.

```c
struct svs_stream_interface_ops {
    uint32_t version;          // Set by SVS_INIT_STREAM_OPS
    size_t struct_size;        // Set by SVS_INIT_STREAM_OPS
    size_t (*read)(void* self, void* buf, size_t n, svs_error_h out_err);
    bool (*write)(void* self, const void* buf, size_t n, svs_error_h out_err);
};

struct svs_stream_interface {
    struct svs_stream_interface_ops* ops;
    void* self;                // User-defined state
};
typedef struct svs_stream_interface* svs_stream_i;

// Initialisation macros
static svs_stream_ops_t my_stream_ops =
    SVS_INIT_STREAM_OPS(my_read_func, my_write_func);
static svs_stream_t my_stream = SVS_MAKE_INTERFACE(user_state, my_stream_ops);
```

**Callback contracts:**

- **`read`** — Read at most `n` bytes into `buf`. Return the number of bytes read; return
  0 to signal end of stream. Short reads are not errors; the library will call again as
  needed. To report a read error, set `out_err` via `svs_error_set()` and return 0 — this
  aborts the load with that error code, unlike returning 0 with no error set, which is a
  clean end of stream. This differs from `write`, which signals failure through its return
  value. Required for load operations; may be NULL for write-only streams.
- **`write`** — Write exactly `n` bytes from `buf`. Return `true` on success. A partial
  write must be reported as failure. Required for save operations; may be NULL for
  read-only streams.

**Threading:** Both callbacks are invoked serially from the thread that called the streaming
save or load function. No synchronization between concurrent stream operations is required.

**Lifetime:** The operations table is copied by value; `self` is retained as a bare pointer
and only needs to remain valid until the streaming function returns. Data is copied out of
the stream during load, so the stream buffer need not persist after the call completes.

**Encodings:** SVS supports two mutually exclusive stream encodings identified by an 8-byte magic
at offset zero: the native stream encoding (`"SVS_STRM"`) and a tar-like directory archive. The load
functions accept both transparently; detection is handled by SVS internals. `svs_index_save_stream`
produces only the native encoding by design, so the save and load halves are deliberately asymmetric.
An index written to disk via `svs_index_save` cannot be streamed, because the C layer does not
expose the machinery to pack a directory archive into stream form. Streaming is therefore
self-sufficient only for indexes that were themselves stream-saved.

**Read-ahead behavior:** The native stream encoding carries no total length. During load, the
library may read up to 64 KiB past the logical end of the index data, so callers embedding an
index inside a larger stream must frame the payload themselves (e.g. with a length prefix) and
bound the stream reads to that frame.

## API Overview

A concise map of the public surface. See [svs/c/svs_c.h](../include/svs/c/svs_c.h)
for full signatures, parameters, and Doxygen documentation.

### Headers

- `svs/c/svs_c.h` — main C API (all functions and types below)
- `svs/c/svs_c_config.h` — configuration macros (`SVS_API`, `SVS_DEPRECATED`)
- `svs/c/svs_c_version.h` — generated; `SVS_C_API_VERSION[_MAJOR|_MINOR|_PATCH|_STRING]`

### Types

- **Opaque handles** (`_h`): `svs_error_h`, `svs_index_h`, `svs_index_builder_h`,
  `svs_algorithm_h`, `svs_storage_h`, `svs_search_params_h`
- **Enums** (`_t`): `svs_error_code_t`, `svs_distance_metric_t`,
  `svs_algorithm_type_t`, `svs_data_type_t`, `svs_storage_kind_t`,
  `svs_threadpool_kind_t`, `svs_allocator_kind_t`, `svs_sync_kind_t`
- **Custom interfaces**: `svs_threadpool_i`, `svs_allocator_i`, `svs_id_filter_i`, and
  `svs_stream_i` (versioned ops-table + `self` pointer; build with `SVS_INIT_*_OPS()` /
  `SVS_MAKE_INTERFACE()`)
- **Value structs**: `svs_search_results_t` (CSR result buffer),
  `svs_memory_breakdown_t`, `svs_dynamic_index_params_t`

### Function groups

| Group | Key functions |
|-------|---------------|
| **Version** | `svs_get_version`, `svs_get_version_string` |
| **Error** | `svs_error_create` / `_free` / `_set` / `_ok` / `_get_code` / `_get_message` |
| **Algorithm** | `svs_algorithm_create_{vamana,flat}`, `svs_algorithm_get_type`, `svs_algorithm_vamana_{get,set}_{alpha,graph_degree,build_window_size,use_search_history}`, `svs_algorithm_free` |
| **Storage** | `svs_storage_create_{simple,sq,lvq,leanvec}`, `svs_storage_get_kind`, `svs_storage_free` |
| **Search params** | `svs_search_params_create_{vamana,flat}`, `svs_search_params_flat_get_{data,query}_batch_size`, `svs_search_params_vamana_get_window_size`, `svs_search_params_vamana_{get,set}_buffer_capacity`, `svs_search_params_get_prefetch_{lookahead,step}`, `svs_search_params_set_prefetch`, `svs_search_params_free` |
| **Builder** | `svs_index_builder_create`, `svs_index_builder_set_{storage,threadpool,threadpool_custom,allocator,allocator_custom}`, `svs_index_builder_free` |
| **Memory estimation** | `svs_index_builder_estimate_memory`, `svs_index_builder_estimate_memory_dynamic[_ex]`, `svs_index_builder_estimate_search_memory`, `svs_index_builder_estimate_search_memory_dynamic[_ex]`, `svs_index_builder_get_default_blocksize_bytes` |
| **Index lifecycle** | `svs_index_build`, `svs_index_build_dynamic[_ex]`, `svs_index_convert`, `svs_index_convert_dynamic[_ex]`, `svs_index_load`, `svs_index_load_dynamic[_ex]`, `svs_index_load_stream`, `svs_index_load_stream_dynamic[_ex]`, `svs_index_save`, `svs_index_save_stream`, `svs_index_free` |
| **Dynamic ops** | `svs_index_dynamic_{add_points,delete_points,has_id,consolidate,compact,get_sync_kind}` |
| **Introspection** | `svs_index_get_num_threads` / `set_num_threads`, `svs_index_get_search_params`, `svs_index_get_distance`, `svs_index_reconstruct`, `svs_index_get_memory_usage`, `svs_index_get_memory_breakdown`, `svs_index_get_size`, `svs_index_get_all_ids` |
| **Search** | `svs_index_search_topk` (+ deprecated `svs_index_search`), `svs_index_search_range`, `svs_search_results_row`, `svs_search_results_free`, `svs_id_filter_hit_rate_sufficient` |

### Conventions

- Every fallible call takes a trailing optional `svs_error_h out_err` (may be `NULL`).
- Handles are not internally synchronized, except dynamic indices created with a
  `sync_kind` other than `SVS_SYNC_KIND_NONE`.
- Constructors return an opaque handle or `NULL` on failure; other calls return
  `bool`. Out-values are written through `out_*` pointer parameters.
- LVQ/LeanVec require the compression backend and specific x86 ISA support; when
  unavailable, `svs_storage_create_{lvq,leanvec}` return `NULL` with
  `SVS_ERROR_NOT_IMPLEMENTED` or `SVS_ERROR_UNSUPPORTED_HW`.
- `svs_index_search_topk` and `svs_index_search_range` write results into a caller-provided
  `svs_search_results_t` (init with `SVS_INIT_SEARCH_RESULTS()` for library-owned
  buffers, or `SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS()` for caller-owned). Rows use
  a CSR layout (`offsets`/`indices`/`distances`); read them with
  `svs_search_results_row()` and release with `svs_search_results_free()`.

## Next Steps

- See the top-level [../README.md](../README.md) for a quick start, build/consume
  instructions, and a complete end-to-end usage example.
- See [examples/c/](../../../examples/c/) for runnable sample applications:
  - [`simple.c`](../../../examples/c/simple.c) – minimal static index build + search with a custom thread pool
  - [`dynamic.c`](../../../examples/c/dynamic.c) – dynamic index with add / delete / consolidate
  - [`save_load.c`](../../../examples/c/save_load.c) – persisting and reloading indices from disk
  - [`save_load_stream.c`](../../../examples/c/save_load_stream.c) – stream-based index save and load
  - [`flat.c`](../../../examples/c/flat.c) – exhaustive search with a Flat index
