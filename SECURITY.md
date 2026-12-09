# Security

Report suspected vulnerabilities privately to the maintainer through an existing
private contact channel. Include the affected version, impact, and the smallest
safe description that identifies the problem. Keep credentials, personal data,
and working attack payloads out of public issues. GitHub private vulnerability
reporting was disabled when checked on 2026-12-09.

## Audit

Scope: the public repository, static Pages artifact, Python CLI and PyTorch/CUDA
package, CI, and the local coordination tooling used for this pass. FIXED rows
refer to [security PR #23](https://github.com/paapa-kusi/fused-rmsnorm-cuda/pull/23). Repository settings and
deployed content were checked separately from the staged candidate.

| # | Control | Verdict | Evidence or scope |
|---|---|---|---|
| 1 | Frontend and artifact credentials | PASS | Gitleaks 8.30.1 reported zero matches in the source tree, staged Pages, and the locally built wheel and sdist. The source scan included docs, notebooks and nested archives. |
| 2 | Ignore credentials and private inputs | FIXED | [Ignore rules](.gitignore) cover environment files, private-data directories, key files, and common token filenames. Verify with `git check-ignore .env example.key access_token kaggle.json private-data/sample`. |
| 3 | History, secret scanning and push protection | PASS | Redacted Gitleaks log and reachable-blob scans found zero matches across fetched public and local refs. GitHub reported secret scanning and push protection enabled and zero alerts. |
| 4 | Database row-level security | N/A | The application has no database. The local swarm board has a single operator and no tenant data. |
| 5 | Validate external inputs | FIXED | [CLI](app.py) caps capture and sidecar bytes before parsing. The [Windows reader](windows/summarize.py) bounds both inputs, rejects duplicates and nonfinite statistics, and hashes the bytes it parses. Evidence and parity checks also run before generating the explorer. |
| 6 | API route authentication | N/A | The Pages site has no backend API routes. |
| 7 | Per-user ownership | N/A | No application accounts or per-user records exist. |
| 8 | Account rate limits | N/A | The project has no signup, login or password reset. |
| 9 | AI endpoint rate limits | N/A | The shipped application has no AI endpoint or API client. |
| 10 | Spending controls | N/A | The shipped application has no provider billing path. Colab experiments use operator-approved session caps. Account-wide billing settings are outside this audit. |
| 11 | Parameterized SQL | PASS | The product has no SQL. The local swarm board uses fixed statements with bound parameters for task, note and lease values. |
| 12 | XSS | PASS | [Explorer](showcase/explorer.js) inserts dynamic labels as text and allowlists query values. The generator checks escaped evidence rendering. Staged browser scans preserve CSP, check browser errors, and include the explorer and brand pages. Axe uses the loaded styles without network preloads. |
| 13 | CORS | N/A | Pages serves static content and the browser app calls no cross-origin APIs. |
| 14 | HTTPS and HSTS | FIXED | Staging rejects HTTP resource URLs. GitHub reported HTTPS enforcement enabled. A live HEAD response carried HSTS with max-age 31556952. |
| 15 | Cookie attributes | N/A | The site sets no application cookies. The inspected Pages response had no Set-Cookie. |
| 16 | Passkeys and password storage | N/A | There are no application accounts, sign-in or password storage. |
| 17 | Session expiration | N/A | The product creates no sessions or auth tokens. |
| 18 | CSRF | N/A | The static application sends no state-changing requests. |
| 19 | Upload validation | N/A | There is no uploader or application server. |
| 20 | Private storage buckets | N/A | No storage buckets are provisioned by the project. The designated Pages artifact is public. |
| 21 | Webhook verification | N/A | The repository ships no webhook receiver. |
| 22 | Safe user-facing errors | FIXED | Capture CLI paths now surface concise read and decode errors. [CLI tests](tests/test_workflow.py) and [Windows tests](tests/test_windows_capture.py) assert controlled failures. |
| 23 | Privacy in logs and evidence | FIXED | Current research and handoff notes dropped internal environment labels. Current docs, evidence and the two tracked trace archives were checked for common identifiers. Both tracked notebooks had zero saved outputs. Historical content remains in Git. |
| 24 | Dependency vulnerabilities | FIXED | Both npm lockfile audits were clean. pip-audit found advisories in the old Torch, setuptools and wheel pins. The CPU dependency lock now uses Torch 2.13.0 and setuptools 84.2.1. The build uses setuptools 84.2.1 and drops its separate wheel dependency. The audit queried the base Torch version for the CPU wheel and reported zero advisories across the locked runtime versions. |
| 25 | Dependency names and pins | PASS | Both npm locks resolved in npm audit. The pinned Python CI tools resolved in pip-audit. CI on Linux x86-64 CPython 3.12 uses an exact official CPU wheel and a hash-locked dependency set. Other Python CI tools are direct pins. The public package allows a Torch version range. Archived comparator runs retain their original Torch pins. |
| 26 | Prompt injection | N/A | The application sends no scraped documents or user input to an LLM. |
| 27 | Agent hygiene | PASS | Redacted scans covered the security worktree and local board data. No GPU session was started during this pass. Earlier hardware provenance is recorded with the corresponding captures. |
| 28 | Tools, skills and Action pins | FIXED | Both workflows pin every `uses:` reference to a full commit. The audit inventory below records the tools and sources used. |
| 29 | Browser policy and response headers | FIXED | [Staging](.github/ci/stage_pages.py) emits CSP and `no-referrer` metadata on each page, with hashed inline styles and no `unsafe-inline`. Live HSTS is provider-managed. |
| 30 | Defensive review and regressions | PASS | Independent review challenged all 30 controls. CPU tests check malformed capture input, staged resource validation and public forward tensor guards. Prior GPU evidence covers native odd shapes and noncontiguous inputs. This pass did not rerun CUDA or audit internal dispatcher calls as a public interface. The package has no checkpoint loader. |

### Audit inventory and limits

- The audit used T3 Code delegation and GitHub read operations. Local checks used
  Gitleaks, npm audit, pip-audit, and Playwright with axe-core.
- GitHub Actions used by [CI](.github/workflows/ci.yml) and
  [Pages](.github/workflows/pages.yml): checkout, setup-python, setup-node,
  configure-pages, upload-pages-artifact, deploy-pages, and upload-artifact.
  Checkouts disable credential persistence. The default token is read-only,
  deployment is gated on `main`, and no workflow uses `pull_request_target`.
- References read for the project workflow include
  [Swarmory](https://github.com/vtrivedy/swarmory/tree/7da4c79e63aa9b7c8e68bb4e578a662c49591075),
  [research-depth](https://github.com/vtrivedy/skills/tree/0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b)
  and [TDD](https://github.com/mattpocock/skills/blob/5beb35b040e3de97e54fa9e386d7e42d15c295c2/skills/engineering/tdd/SKILL.md).
  Local Superpowers, complexity and glossary instructions were used in prior
  project work. Their installed copies have no verified upstream revision.
  No setup scripts from these skill sources were run.
- Pages does not expose custom headers. CSP in a meta tag cannot set
  `frame-ancestors`; an external site can still frame the page. The inspected
  response did not advertise `X-Content-Type-Options: nosniff`. HSTS cannot be
  set through metadata.
- Repository settings showed unprotected `main` and no rulesets on 2026-12-09.
  Account configuration, unreferenced Git objects, and arbitrary live CUDA
  inputs fall outside the audit.

### Open Dependabot proposals

| PR | Risk and disposition |
|---|---|
| #1 | setup-node v7 changes the action major. Review runner and cache behavior before adopting. |
| #2 | upload-artifact v7 changes several major versions. Review artifact format and caller compatibility. |
| #3 | deploy-pages v5 affects the production deployment path. Review permissions and validate a preview deployment first. |
| #4 | configure-pages v6 affects Pages configuration. Review its inputs and deploy compatibility together. |
| #5 | upload-pages-artifact v5 affects the Pages artifact producer. Validate compatibility with deploy-pages. |
| #6 | Torch 2.15.0 changes the Python compatibility floor. This audit addresses the older pin with 2.13.0. |
