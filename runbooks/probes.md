---
document_id: probes
title: Investigate readiness failures
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Investigate readiness failures

## Meaning
A Running pod can still be unready. Services normally send traffic only to ready endpoints.
## Checks
Read the Deployment readinessProbe. Read events for the exact pod UID. Read application startup logs or its versioned API contract to learn its current endpoint and port. Compare the protocol, path, and port. HTTP 404 often means the application was reached but did not serve that path. Connection refused is a different failure.
## Safe action
Recommend a probe correction only when current application evidence establishes the correct endpoint. A Deployment field can itself be wrong. Never copy an old path without checking the current application version.
