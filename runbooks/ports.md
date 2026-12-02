---
document_id: ports
title: Investigate application ports
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Investigate application ports

## Checks
Compare Service port and targetPort, named ports in pod templates, and current application listener information. A declared containerPort does not prove that the process is listening. Inspect events and application logs.
## Version changes
A recent image may expose a new port or path. Prefer the versioned application contract and live observations over an old incident. If these disagree, report the conflict rather than choosing the newest document automatically.
