# Local demonstration

Use synthetic JPEG, PNG or WebP fixtures and a disposable local account. Keep the classifier disabled. See [local startup](DEPLOYMENT.md).

1. Open System Health, refresh it and visit a protected page while signed out. Expect a sign-in prompt.
2. Register, sign in and reload the dashboard. Open Lesion History. Create a named record and attach a synthetic photograph.
3. Inspect quality and feature limitations. Try an invalid file and verify that no extra record appears. Add a second valid photograph and check the ordering.
4. Select previous and current images. Review the pair, confirm only when appropriate and compare. Explain any unreliable alignment or missing image artifacts. A visual difference alone cannot establish change in a lesion.
5. Refresh model status. With no approved bundle, expect an unavailable notice and no Run model action. A failed status check has a separate retry message. Existing saved results remain readable.
6. If authorized for external calls, run Guided Analysis on the confirmed synthetic pair. Otherwise skip it and use a stored-record report. Download the PDF and verify that no invented model section appears. Refresh to clear transient guided text.
7. Sign out. Use a second account and revisit the first account’s lesion link. Expect no access to its contents.

## Deferred demonstration

After independent approval, use authorized development inputs to verify real scores, the optional opacity slider and the latest-score PDF. Switch saved versions and check that previous scores appear only for a matching digest, version and basis. Disable the model and confirm that history remains readable. Never use fixture predictions to demonstrate model performance.
