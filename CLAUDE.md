# transcribe

Standalone Whisper speech-to-text service. Public MIT project: no private app
names, hostnames or IPs in code, tests or docs.

## Changelog

Every change a user would notice adds one plain-language line to
`CHANGELOG.md`, under `## [Unreleased]`, in the same commit as the change.
Put it under the right heading: `Added`, `Changed`, `Fixed`, `Removed` or
`Security` (create the heading if it is missing).

- Write it for a person using transcribe, not for a developer: what they can now
  do or what behaves differently, not which file changed.
- Internal refactors, tests, build tweaks and documentation edits stay out.
- It is not a copy of the git log: one line per user-visible change, however
  many commits it took.
- Do not rename `[Unreleased]` or add version sections yourself; that happens
  at release time.
