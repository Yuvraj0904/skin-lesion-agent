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

## Local dg-v1 activation

Run from the project root in PowerShell with Docker Desktop running and the existing local environment configured. The script uses the existing .venv-ml environment. It checks the original archive, eight checksums, exact metadata pin, five CPU contracts and evaluation linkage. Verification alone leaves the application inactive.

```powershell
Set-Location 'D:\Minor project\skin-lesion-agent'
.\scripts\dg_v1_local.ps1
```

The owner approved local dg-v1 activation. The normal stack was activated, rolled back and restored successfully. Use the following command for the approved research prototype. The script verifies the archive into a separate versioned directory under artifacts/approved, sets the model directory and digest for this Compose invocation, and starts all services. It keeps optional score explanations off. It checks the internal model status and read-only mount. It never writes credentials or changes .env.

```powershell
.\scripts\dg_v1_local.ps1 -Activate
docker compose ps
Invoke-RestMethod http://localhost:5000/api/health/ready
```

Open http://localhost:5173 and sign in. Confirm dg-v1 in Assessment history and use a synthetic photograph. Verify the six raw, uncalibrated scores, image attribution, version and downloadable PDF. Use the [demo script](DEMO_SCRIPT.md). A later plain Compose recreation may revert to the inactive defaults. Use the approved command for subsequent model-enabled starts.

To disable inference, run the following command. It recreates the application with the empty pin and checks that the model is unavailable. Saved history remains readable. Preserve the verified files for future review.

```powershell
.\scripts\dg_v1_local.ps1 -Rollback
```

If a startup or status check fails, use rollback before investigating. Do not remove volumes. The local prototype has no clinical authorization. Keep real patient data out of demonstrations.

## Local configuration review

The running development stack published React and Express only on loopback. MongoDB shared the internal database network with Express. The agent shared its network with Express and retained outbound access for Gemini. Neither MongoDB nor FastAPI exposed a host port. The model mount was read-only. The API rejected an untrusted origin with HTTP 403 and no CORS grant.

The browser session used HTTP-only, SameSite=Lax cookies. Secure is false for local HTTP. Proxy trust is zero. The local API limits are 100 general, 10 authentication and 10 analysis requests per 15 minutes. JWT and internal service secrets were configured and distinct. The backend logger redacts sensitive fields. Production requires secure cookies, TLS, shared rate limiting, a protected secret store and separate retention and consent review.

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
