---
document_id: crashloops
title: Investigate repeated container crashes
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Investigate repeated container crashes

## Checks
Inspect restart count, last termination reason, exit code, current logs, previous logs, and events for the same pod UID. Distinguish OOMKilled, invalid startup configuration, and process failures. A restart status alone is not a root cause.
## Limits
If logs are unavailable or the image version changed, state what is unknown. Do not recommend deleting all pods as a diagnosis. Do not reuse a former memory limit without current evidence.
