# MongoDB storage and ownership

The Mongoose schemas in `backend/src/models` define these relationships. Public IDs are scoped to the authenticated owner. MongoDB does not enforce foreign keys.

```mermaid
erDiagram
  users ||--o{ lesions : owns
  lesions ||--o{ lesion_records : contains
  lesions ||--o{ lesion_comparisons : summarizes
  lesion_records ||--o{ lesion_comparisons : previous
  lesion_records ||--o{ lesion_comparisons : current
  lesion_records ||--o{ embedded_predictions : embeds
  users {
    ObjectId _id PK
    string email UK
    string password
  }
  lesions {
    ObjectId userId FK
    string lesionId
    string name
    int recordCount
  }
  lesion_records {
    ObjectId lesionRef FK
    string recordId
    date uploadTimestamp
    object imageReference
  }
  lesion_comparisons {
    string comparisonId
    string previousRecordId
    string currentRecordId
    object artifactKeys
  }
  embedded_predictions {
    string version
    string artifact_sha256
    string image_sha256
    date predictedAt
  }
```

| Collection | Unique key | Stored information |
| --- | --- | --- |
| users | Normalized email | Name, bcrypt password hash and timestamps |
| lesions | userId, lesionId | Description, original reference, upload dates, record count, analysis and comparison summaries |
| lesion_records | userId, lesionId, recordId | Notes, validation, quality, features, original flag, storage reference and optional mlPredictions |
| lesion_comparisons | userId, lesionId, comparisonId | Confirmed pair, timestamps, alignment, reliability, detected differences, limitations and available artifact keys |

The prediction box represents an embedded array. Each entry holds raw and optional calibrated six-class values, optional base64 PNG attribution and optional checked explanation. Each vector must sum to one within 0.000001. The metadata digest binds the version and member hashes. A conditional append matches the owner, lesion, record and image digest and excludes a previously saved artifact digest. Concurrent callers can read the winning result. A new bundle needs a new digest. Earlier entries remain intact.

Original JPEG, PNG or WebP bytes live in backend storage. The reference includes key, MIME type, size and SHA-256. Comparison PNGs have separate keys and lack equivalent digest verification. Guided text and rendered PDFs are transient. Back up storage and MongoDB together. Restrict backups as carefully as the live database.
