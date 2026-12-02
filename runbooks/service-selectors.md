---
document_id: service-selectors
title: Investigate Service selectors
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Investigate Service selectors

## Checks
Read the Service selector, list actual pod labels, and read EndpointSlices belonging to the Service. A selector matches only when all its key/value pairs match a pod. Empty endpoints alone do not prove a selector problem: matching pods may be unready.
## Compare sources
If no pod labels match the selector, explain the mismatch using the actual values. If pods match, check their readiness and compare targetPort with the container port. Avoid changing workload labels without understanding ownership.
## Safe action
Recommend the smallest correction to the intended Service selector. This project does not execute networking remediation.
