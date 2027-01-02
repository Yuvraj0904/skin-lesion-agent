# How DermaGuard handles a photograph

## System architecture

```mermaid
flowchart LR
  UI[React and Vite] -->|Cookie and HTTPS in production| API[Express]
  API --> DB[(MongoDB)]
  API --> Files[Originals and comparison PNGs]
  API -->|Private HTTP| Agent[FastAPI]
  Agent --> CV[OpenCV]
  Agent --> PDF[ReportLab]
  Agent --> Graph[LangGraph]
  Graph -->|Optional external calls| Gemini[Gemini]
  Agent --> ORT[ONNX Runtime CPU]
  Bundle[Read-only dg-v1 bundle] --> Pin{Approved digest and member hashes}
  Pin -->|Verified| ORT
  Pin -->|Missing or rejected| Offline[No new inference]
  ORT --> Scores[Mean logits and raw scores]
  Scores -->|Optional| Graph
```

Express owns the session, record lookup and storage keys. FastAPI receives request-scoped data. It has no database credentials or direct history access. Keep it off public networks. The [API reference](API_REFERENCE.md) lists the internal routes that rely on network isolation.

## Independent evaluation boundary

```mermaid
flowchart LR
  A[Explicit frozen-test authorization] --> B[Verify locked dg-v1 and private manifests]
  B --> C[Check patient separation]
  C --> D[Five CPU members and mean logits]
  D --> E[Aggregate held-out results]
  E --> F[Reviewed results and limitations]
  F --> G[Authorized local activation]
  G --> H[Rollback preserves history]
  H --> I[Restore pinned bundle]
```

The notebook has no training, selection or deployment path. The local application uses a separately approved model pin. Rollback clears the pin while preserving historical results.

## Authentication

```mermaid
sequenceDiagram
  participant U as Browser
  participant E as Express
  participant M as MongoDB
  U->>E: Register with name, email and password
  E->>M: Save normalized account and password hash
  U->>E: Login with email and password
  E->>M: Look up account
  E->>E: Verify password and sign JWT
  E-->>U: Set HTTP-only cookie
  U->>E: GET /api/auth/me on reload
  alt Valid session
    E-->>U: Public user profile
  else Missing or invalid cookie
    E-->>U: 401 and anonymous navigation
  end
  U->>E: POST /api/auth/logout
  E-->>U: Clear cookie
```

Protected React routes control navigation. Express independently checks ownership for every lesion, image, comparison, prediction and report. An authenticated non-owner receives a missing-resource response.

## Image analysis

```mermaid
flowchart TD
  A[Create or follow up] --> B{Valid upload and ownership?}
  B -->|No| C[Reject request]
  B -->|Yes| D[Decode and assess quality]
  D --> E[Compute features when reliable or record limitations]
  E --> F[Store image digest and timestamped record]
  F --> G[Display timeline]
  G -->|Explicit prediction| H{Verified model available?}
  H -->|No| I[Keep history accessible]
  H -->|Yes| J[Verify image and run or reuse inference]
  J --> K[Validate identity and scores before saving]
```

Quality and experimental segmentation are independent of the classifier. A photograph can have limited features or poor alignment. The UI preserves the reasons. PDF generation uses the authorized record and can include its latest verified scores. Guided analysis disappears on refresh.

## LangGraph orchestration

```mermaid
flowchart LR
  S[Guided request] --> L[Gemini planner]
  L -->|Validated calls within budget| T[Request-scoped tools]
  T --> L
  L -->|Finish| F[Finalize and check claims]
  F --> R[Educational summary or deterministic fallback]
  V[Validated scores] --> E[Choose calibrated or raw basis]
  E --> P[Optional Gemini plan]
  P --> A{Allowed rank statement?}
  A -->|Yes| D[Format local values]
  A -->|No| N[Omit explanation]
```

The guided graph in `lesion_analysis_graph.py` can request quality, preprocessing, features, history, comparison, safety and reporting. A missing external reference provider yields unavailable evidence. Timeouts and failed requests can return errors. The separate `ml_explanation.py` graph sends six numbers with class labels and instructions. Only an exact lead or top-two plan can select a template. Ties for first place suppress it. Prose filters are conservative and cannot prove semantic correctness.

## Longitudinal comparison

```mermaid
flowchart TD
  A[Choose two photographs] --> B{Same owner and lesion with explicit confirmation?}
  B -->|No| C[Stop]
  B -->|Yes| D[Verify stored images]
  D --> E[OpenCV alignment and reliability checks]
  E --> F[Persist limitations and available artifacts]
  F --> G[Review photographic differences]
  H[Choose saved score version] --> I{Previous upload matches version and digest?}
  I -->|No| J[Show current scores alone]
  I -->|Yes| K[Compare raw with raw or calibrated with calibrated]
```

The score panel uses the preceding timeline record independently of the pair chosen for OpenCV. If calibration is missing on the previous record, switch to raw scores. Neither comparison establishes biological change.
