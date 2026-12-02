---
document_id: configuration
title: Investigate missing configuration
owner: personal-project
updated_at: "2026-11-30T00:00:00Z"
last_reviewed_at: "2026-11-30T00:00:00Z"
applies_to: {}
---
# Investigate missing configuration

## Symptoms
A pod may wait with CreateContainerConfigError before application code starts. CrashLoopBackOff is a different symptom: a container started and then repeatedly exited.
## Checks
Read container waiting reasons and current pod events. Events may identify a missing ConfigMap or key. Compare the Deployment configuration references with the event. Application logs can be unavailable when a container never started.
## Safe action
Recommend restoring the named configuration or correcting its reference. Do not read Secret values or invent configuration contents. An unavailable log stream is not evidence that the application is healthy.
