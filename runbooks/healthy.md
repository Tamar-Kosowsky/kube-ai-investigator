---
document_id: healthy
title: Decide whether no fault was found
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Decide whether no fault was found

## Required checks
Scope the claim to the selected resource. For a Deployment check observed generation, updated replicas, ready pods, and recent failures. For a Service check selector matches, endpoint readiness, and ports. A successful API request alone does not mean the workload is healthy.
## Limits
If required tools fail or observations conflict, return inconclusive. Say no fault was found in the inspected scope; do not claim every part of the cluster is healthy.
