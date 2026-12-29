# Operations and recovery

## Local development

Use Docker Compose from the repository root. Copy .env.example only if .env is absent. Generate distinct private values for JWT_SECRET and INTERNAL_SERVICE_TOKEN. Configure matching MongoDB credentials in the initialization variables and BACKEND_MONGODB_URI. Initialization settings apply to a new database volume. Keep existing volumes and credentials paired. Never put a private value in a VITE variable.

```powershell
docker compose --env-file .env.example config --quiet
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
Invoke-RestMethod http://localhost:5000/api/health/ready
```

Open http://localhost:5173. Keep FRONTEND_URL, ALLOWED_ORIGINS and VITE_API_BASE_URL consistent with the chosen hostname and ports. MongoDB and FastAPI are internal. The agent requires a nonempty GEMINI_API_KEY setting. The template placeholder disables live use in development. Standalone services use their own templates with the same internal token. The agent and backend storage directories must be writable by their service users.

## Model loading

Build the agent from the project root with its Dockerfile-specific allowlist. The image includes ONNX Runtime and the shared runtime modules. Set ML_MODEL_DIR to a dedicated host directory. Compose binds it read-only at /models. Standalone use requires ML_ARTIFACT_DIR, the repository on PYTHONPATH and the CPU runtime dependencies.

Leave ML_METADATA_SHA256 empty and ML_GEMINI_EXPLANATIONS false until separately authorized. An approved directory must contain metadata.json and fold_0.onnx through fold_4.onnx. Pin the digest from the independent review record. Restart the agent after an authorized switch. Verify status through the authenticated API and check the expected version and digest. A missing or rejected bundle should leave ordinary history usable. Roll back by restoring the previous approved directory and matching digest together or disabling inference. Existing records retain their versions.

## Before production

- Replace development bind mounts and reload commands with immutable tested images. Serve the built frontend over TLS. The sample Nginx configuration is separate from Compose. Set proxy timeouts above the backend analysis budget and align upload limits.
- Set NODE_ENV and ENVIRONMENT to production. Use a managed secret store, production Gemini configuration, least-privilege MongoDB access, secure cookies, appropriate SameSite policy and exact origin allowlists. Configure TRUST_PROXY for the actual trusted hop count. Review CSRF protection.
- Keep FastAPI private, especially image endpoints without token checks. Restrict service egress and review consent, data retention and provider handling before enabling external analysis. Avoid sensitive request bodies in logs.
- Provide encrypted persistent volumes, shared throttling for multiple replicas, readiness monitoring and an alert for unexpected changes in model availability. Exercise recovery before release. No public deployment is configured here.

## Backup and recovery procedure

1. Quiesce writes and wait for in-flight uploads and comparisons. Record application image versions, schema revision and approved artifact digest.
2. Use an authenticated MongoDB dump of the application database or a consistent database snapshot. Snapshot backend_storage and agent_storage at the same recovery point. Retain encrypted, access-controlled copies with checksums. Back up artifact releases separately and keep secrets in the secret manager. Resume writes after capture.
3. Restore to a separate empty environment with distinct storage and no external calls. Verify checksums, restore MongoDB including indexes, restore file ownership and permissions, and reconnect the matching application version. Leave inference disabled until the release is verified.
4. Check counts, index uniqueness, authorized image hashes, comparison PNG availability, cross-user denial, saved version history and PDF generation. Record recovery time and data loss window. Switch traffic only after review and keep the prior environment available for rollback.

## Synthetic recovery evidence · 2026-12-29

Run `node --test backend/tests/recovery.mongo.integration.js` from the repository root with Docker and backend dependencies installed. The test uses two disposable MongoDB 7 containers with temporary database storage and dynamically assigned loopback ports. It checks that the target is empty, transfers a compressed mongodump archive and restores into the second container. It copies the original image directory through a separate backup directory. The test removes its own temporary files and stops both containers.

MongoDB restored two documents with zero failures. The lesion, linked record, image references and index definitions matched the source. The application service returned the original PNG bytes for the owner, denied a different identity with 404 and rejected a deliberately corrupted restored copy. The first run exposed a difference in index listing order. Sorting by index name before comparing definitions resolved the false failure. The successful run took 5.69 seconds including setup and cleanup.

The drill covered a quiescent synthetic database with two owner identifiers and one image. It exercised service-level access rather than login. Production encryption, credentials, concurrent writes, comparison artifacts, user accounts, full-volume recovery and recovery objectives remain unverified. The measured duration applies only to this fixture.
