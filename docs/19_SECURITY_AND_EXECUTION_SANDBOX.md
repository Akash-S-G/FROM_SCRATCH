# 19 — Security and Execution Sandbox

## 1. Purpose

Generated code and repository content are untrusted. A capable code-generation model can generate programs that consume resources, access files, open network connections or attempt destructive actions. Execution and tool use must be controlled independently of model alignment.

## 2. Threat model

Threats include:
- infinite loops and excessive CPU use;
- memory exhaustion and oversized allocations;
- filesystem traversal, deletion or modification;
- network access and data exfiltration;
- subprocess creation and privilege escalation;
- malicious build scripts and compiler plugins;
- dependency supply-chain risks;
- prompt injection in source comments, README files, issues or documentation;
- secret leakage through prompts, logs or generated artifacts;
- repository corruption from autonomous edits.

## 3. Sandbox baseline

- Run untrusted code as an unprivileged user.
- Use an isolated container or stronger sandbox boundary.
- Disable network access by default.
- Mount only a temporary workspace and required read-only toolchain resources.
- Apply CPU, memory, wall-clock, process-count and output-size limits.
- Restrict filesystem paths and system calls where practical.
- Remove the environment after each job.
- Capture stdout, stderr, exit code, resource usage and termination reason.
- Avoid mounting host home directories, SSH agents, cloud credentials or Docker sockets.

A container alone is not automatically a complete security boundary. Higher-risk deployments should consider stronger OS-level isolation and carefully reviewed runtime configuration.

## 4. Tool permissions

Use explicit permission tiers:
1. Read-only inspection.
2. Compile and test in sandbox.
3. Modify files in isolated branch/worktree.
4. Run approved development tools.
5. Commit or publish only with explicit authorization.

The model must not grant itself more permissions. The orchestrator enforces the policy.

## 5. Prompt injection and untrusted data

Source comments, build logs, web documentation and repository files may contain instructions intended to manipulate the model. Treat such material as data. Separate system policy from retrieved content and tool output. Tool output cannot override permission rules.

## 6. Secrets and private data

- Do not add credentials to training examples.
- Redact secrets from logs and tool outputs.
- Keep API keys out of model context where possible.
- Use short-lived, scoped credentials for permitted integrations.
- Do not train on private repositories without authorization.

## 7. Build-system safety

Build systems may execute arbitrary commands. Do not assume a repository's CMake, Makefile, shell scripts, package hooks or code generators are safe. Run them in the same or stronger isolation as generated programs, with network and resource restrictions.

## 8. Verification limits

A clean build or passing test suite does not guarantee that code is secure. Use static analysis, sanitizers, fuzzing, threat-specific tests and human review according to risk. Report which checks were actually performed.

## 9. Audit trail

Record task ID, tool invoked, arguments, permission tier, working directory, toolchain identity, start/end status, resource usage, artifacts and result. Avoid storing unnecessary sensitive source content in telemetry.
