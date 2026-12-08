# Execution and Data Flow
Last updated: 2026-12-08

## Layered Architecture

The backend uses a one-way ownership flow:

`API router -> contract model -> operational service -> repository -> database/filesystem/provider`

API routers translate HTTP concerns and delegate work. Contract models define
the request and response boundary. Services own business rules and
orchestration. Repositories own persistence and query details. Configuration,
common catalogs, and managed-job infrastructure are shared inward-facing
dependencies rather than a second domain layer.

## Key Module Responsibilities

- `server/api/*`
  - HTTP routing, dependency construction, status codes, multipart handling,
    and HTTP error mapping. Routers do not contain persistence logic.
- `server/contracts/*`
  - Pydantic request, response, settings, and report contracts shared at the
    API and service boundary. These modules do not import API, service, or
    repository implementations.
- `server/configurations/*`
  - Environment loading, typed startup configuration, typed application
    runtime defaults, sparse runtime overrides, and database configuration.
    One process-level `ServerSettings` snapshot is resolved for the application;
    runtime updates atomically replace only runtime-editable nested models.
- `server/services/*`
  - Operational business logic, validation, orchestration, and report
    workflows. `services/benchmark_reports.py` owns benchmark report
    persistence orchestration.
- `server/repositories/*`
  - Dataset, tokenizer-report, benchmark-report, database, query, and schema
    persistence boundaries. Repositories do not call API or service modules.
- `server/common/*`
  - Shared metric catalogs, benchmark metric definitions, logging, and small
    cross-cutting helpers with no feature-service ownership.
- `app/client/angular/app/core/api/*`
  - Typed HTTP clients and the canonical API models used by signal stores.
- `app/client/angular/app/core/state/*`
  - Signal-based catalog, report, persistence, and modal state. Page components
    consume state and rendering helpers rather than reconstructing API rules.

The current import boundary is checked by
`tests/unit/test_application_contracts.py`.

## Configuration and schema flow

The bootstrap loads `.env` values, then resolves the independent
`<TKBEN_DATA_DIR>/database-config.json` file before the database opens.
`create_app()` places that immutable bootstrap snapshot on application state.
Lifespan startup initializes the selected database and binds
`RuntimeSettingsStore` to its `application_runtime_settings` row. Settings API
updates commit before replacing the in-memory snapshot; dashboard UI
preferences use an independent row revision and commit before the client marks
them saved. Later operations see the new values while existing operations
retain their captured snapshot. The
Database Settings API validates and initializes a target before replacing the
shared backend; a request gate drains ordinary operations and managed jobs must
be idle. PostgreSQL uses the fixed `postgresql+psycopg` driver.

Alembic is the only schema authority. Empty databases are created from the
single baseline revision, while non-empty databases without an Alembic version
row, unknown revisions, multiple heads, or ahead-of-application revisions fail
explicitly. Pre-baseline databases are not adopted or upgraded.

The Windows launcher performs the same startup-oriented checks around the
runtime: it repairs backend and frontend dependency layers independently, builds
the Angular production output only when its browser entry or deterministic
production-input stamp is missing or stale, and validates configured-port
listeners before setup and immediately before process start. An occupied port
is grouped by unique PID and requires explicit interactive approval before that
PID receives one direct termination attempt; redirected launch and unresolved
conflicts abort without silently killing a process tree. This prevents a
previous or unrelated process from being mistaken for the newly requested
backend or preview while keeping process-tree cleanup an explicit maintenance
action.

## Dependency Maps

The implemented backend dependency direction is:

```mermaid
flowchart LR
    API[api routers] --> Contracts[contracts]
    API --> Services[services]
    API --> Config[configurations]
    Services --> Contracts
    Services --> Repositories[repositories]
    Services --> Config
    Services --> Common[common]
    Repositories --> Database[repositories/database]
    Repositories --> Config
    Repositories --> Common
    Database --> Schemas[repositories/schemas]
    Contracts --> Common
```

The target architecture for feature work is the same direction, with shared
contracts and common catalogs kept below the feature services:

```mermaid
flowchart TD
    API[API routers] --> Contracts[Contract models]
    API --> Services[Operational services]
    API --> Config[Configuration]
    Services --> Contracts
    Services --> Repositories[Repositories]
    Services --> Config
    Services --> Common[Common catalogs and helpers]
    Repositories --> Database[Database adapters and schemas]
    Repositories --> Config
    Repositories --> Common
    Database --> ORM[SQLAlchemy entities]
```

Forbidden directions include API modules importing repositories directly,
contracts importing services or persistence, repositories importing services,
and services importing API modules. The removed `server.domain` and
`server.repositories.serialization` paths are not compatibility namespaces;
new code must use the ownership paths above.

## Benchmark Admission and Execution

`POST /api/benchmarks/run` is a thin orchestration endpoint. It validates the
HTTP contract, calls `BenchmarkService.prepare_run()` in a worker thread, maps
known admission failures to HTTP 400, and starts the managed benchmark job.
Preparation performs the rules that need the configured repositories: it
rejects an empty tokenizer or dataset selection, checks persisted tokenizer
identity, source, and canonical artifact availability, checks that the selected
dataset has ready documents, and returns a normalized payload. The
execution mixin retains a defensive ready-document count check at the actual
run boundary.

This keeps admission failures synchronous and deterministic while ensuring
benchmark execution remains off the async request handler.

```mermaid
sequenceDiagram
    participant UI as Angular store
    participant API as POST /benchmarks/run
    participant BS as BenchmarkService
    participant Repo as Dataset/Tokenizer repositories
    participant Jobs as JobManager
    participant Runner as BenchmarkJobService

    UI->>API: normalized BenchmarkRunRequest
    API->>BS: prepare_run(payload) in worker thread
    BS->>Repo: resolve and validate selected assets
    Repo-->>BS: ready dataset and tokenizer state
    BS-->>API: normalized payload
    API->>Jobs: start managed benchmark job
    Jobs->>Runner: execute normalized payload
    API-->>UI: job_id and initial status
```

## Catalog and Report Flows

Catalog reads use synchronous repository calls inside worker-thread service
operations when invoked from async endpoints. The service applies business
filters and returns contract-shaped data; the router owns only HTTP response
construction.

```mermaid
sequenceDiagram
    participant UI as Angular signal store
    participant API as Catalog/report router
    participant Service as Operational service
    participant Repo as Repository
    participant DB as SQLAlchemy session

    UI->>API: list or report request
    API->>Service: validated contract and filters
    Service->>Repo: synchronous query in worker thread
    Repo->>DB: select summary or report data
    DB-->>Repo: persistence rows
    Repo-->>Service: repository records
    Service-->>API: response contract
    API-->>UI: typed response
```

Benchmark report list, load, save, and delete operations belong to
`BenchmarkReportService`, using `BenchmarkReportRepository` for persistence.
`BenchmarkService` prepares and executes benchmarks but does not own report
storage. Tokenizer report storage belongs to
`TokenizerReportRepository`; dataset materialization belongs to
`DatasetRepository`.

```mermaid
sequenceDiagram
    participant API as Benchmark report router
    participant ReportService as BenchmarkReportService
    participant ReportRepo as BenchmarkReportRepository
    participant DB as benchmark_report table

    API->>ReportService: list/load/save/delete request
    ReportService->>ReportRepo: repository operation
    ReportRepo->>DB: summary query or transaction over owned columns/details
    DB-->>ReportRepo: rows or affected count
    ReportRepo-->>ReportService: persistence result
    ReportService-->>API: reconstructed response or not-found result
```

## Managed Jobs

Dataset download, upload and analysis, tokenizer download and report generation,
and benchmark runs execute through `JobManager`. (PDF export and tokenizer
upload are ordinary requests.) `JobRepository` persists each job's type, status, progress,
result/error, timestamps, and internal failure reason in `managed_job`.
Endpoints return after job creation; polling reads the manager's synchronized
state, and cancellation sets a cooperative cancellation event consumed by the
runner. Initialization failures and conflicts are translated by the managed
job HTTP adapter rather than leaking worker exceptions.

Job responses also carry `subject` (the dataset, tokenizer, filename or run the
job acts on) and `cancel_requested`, so a client with no earlier state can
rebuild which items are busy. `subject` is held in memory only: it is complete
for every job that can still be active, and absent from history that predates a
backend restart.

After database migration, application startup loads retained job records and
prunes expired terminal records. A job left `pending` or `running` is changed
to `failed` with an explicit application-restart error and an internal
`application_restart` reason. The API continues to return that job under its
original ID, and cancellation rejects the reconciled terminal state. Workers
are not resumed: current runners do not have generic checkpoints or safe
idempotency guarantees.

```mermaid
sequenceDiagram
    participant UI as JobTrackerService
    participant API as Job endpoint
    participant JM as JobManager
    participant Worker as Background worker
    participant Repo as JobRepository
    participant DB as managed_job table

    UI->>API: start operation
    API->>JM: start(kind, callable)
    JM->>Repo: persist pending state
    Repo->>DB: commit lifecycle row
    JM->>Worker: run callable
    API-->>UI: job_id and initial status
    Worker->>JM: progress or terminal result
    JM->>Repo: persist state and result/error
    Repo->>DB: commit lifecycle update
    loop until terminal state
        UI->>API: GET /jobs/{job_id}
        API->>JM: read status
        JM-->>API: progress/status/error
        API-->>UI: typed job status
    end
    UI->>API: POST /jobs/{job_id}/cancel
    API->>JM: request cooperative cancellation
    Worker-->>JM: cancelled or completed
    Note over JM,DB: Startup restores rows and reconciles in-flight jobs as failed.
```

## Client Operation Tracking

Operations belong to application-scoped services, never to a page, so
navigation neither stops nor restarts them.

- `JobTrackerService` is the only job poller: one loop per job id. It marks a
  job busy from the click, before the server has returned an id.
- A failed or hung status request is retried with capped backoff for as long as
  it takes and shown as reconnecting. A job ends only on a terminal server
  status, or on 404.
- After a reload it lists server jobs and resumes polling. The list is also
  re-read when the Jobs panel opens and after a failed start request.
- The dataset, tokenizer and benchmark stores derive busy state from the tracker
  and react to its `settled$` stream. A result is shown unless the user selected
  something else after starting the work. Each page entry reloads its lists, and
  a failed reload keeps what is shown.
- `OperationsService` owns requests that change state without being jobs:
  database switch (including the follow-up application reload), directory save,
  Hugging Face key actions and PDF export.
- Reads, the validation preview, the connection test and key reveal stay tied to
  their page.
- Only an explicit user action cancels a job.

A browser reload while a file is still being sent, or during a PDF export or
settings change, loses that request's client-side outcome.

## Benchmark Persistence Flow

The benchmark engine produces observations; result construction and report
materialization are separate from report persistence. The job service owns the
managed execution lifecycle, `BenchmarkService` owns benchmark orchestration,
and `BenchmarkReportService` owns the final report transaction.

```mermaid
sequenceDiagram
    participant Job as BenchmarkJobService
    participant Bench as BenchmarkService
    participant Adapter as UniversalTokenizerAdapter
    participant Spool as BenchmarkTextSpool
    participant Engine as benchmark_engine
    participant Builder as BenchmarkResultBuilder
    participant Repo as BenchmarkRepository
    participant Report as BenchmarkReportService
    participant DB as benchmark_report table

    Job->>Bench: run_benchmarks(normalized inputs)
    Bench->>Adapter: load selected tokenizer
    Bench->>Spool: prepare benchmark text
    Bench->>Engine: warmup and timed trials
    Engine-->>Bench: per-batch observations
    Bench->>Builder: build schema-3/report-5 result
    Builder-->>Bench: immutable report payload
    Bench-->>Job: benchmark result
    Job->>Report: save report
    Report->>Repo: persist relational summary and JSON detail snapshot
    Repo->>DB: transaction
    DB-->>Repo: committed report id
    Repo-->>Report: persisted report
    Report-->>Job: report id
```

## Async and Sync Constraints

- FastAPI endpoints are mostly `async def` orchestrators.
- Blocking repository calls, provider access, and CPU-heavy preparation are
  offloaded with `asyncio.to_thread(...)` or run inside `JobManager` workers.
- Job polling and cancellation are short synchronous reads/writes over
  in-memory managed-job state.
- Repository and database operations use synchronous SQLAlchemy sessions.
- Hugging Face discovery failures propagate through the service and become a
  sanitized HTTP 500; an outage is not represented as a successful empty
  catalog.
- The Angular stores debounce filters and use request sequencing or
  `switchMap` so stale catalog/report responses cannot replace newer state.

Async handlers must not execute CPU-heavy work or blocking I/O inline.
