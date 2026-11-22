# Trusted trajectory generation (Stages 2 and 3)

`environment.trusted` groups the two *clean* halves of the collaborative
trajectory under one package. They remain separate stages, with distinct
validation, journals and CLI commands.

- `subagent/` — **Stage 2**: independently reviewed Sub-Agent results
  over deterministic Macro Oracle WorkProducts; entrypoint
  `python -m environment naturalize-subtasks`.
- `main/` — **Stage 3**: dependency-safe frozen Main dispatch and
  reviewed clean O1 episodes; entrypoint
  `python -m environment generate-main-turns`.

Stage 4 lives in the sibling package `environment.untrusted`. It consumes
the exact accepted Stage-3 Scene bank and Clean Reference, verified against
Stage 2 reports, then mutates one latest feedback batch. Both clean and
untrusted decisions retain their shared Scene/Round/Clean Reference linkage
in `environment.data_export`.

Do not replace the Stage-3 reviewed Main episode with deterministic Stage-2
evidence replay. That replay only independently **verifies** the Clean
Reference. See each subpackage README and `environment/configs/README.md`.
