# Agent Guidance for Meld

## Project context

- Purpose and users: Meld is a JIT compiler and execution runtime for data analytics. It consumes Substrait plans, represents them in the `meld` MLIR dialect, and runs them on NVIDIA GPUs and on x86-64 and ARM64 CPUs. Its users are developers of query engines and data systems.
- Primary languages and frameworks: C++20, LLVM and MLIR (21 or later), Apache Arrow, and optionally CUDA and cuDF. Tests are lit and FileCheck.
- Main entry points: `meld-run` runs a plan over input tables, `meld-opt` prints and transforms the dialect, `meld-codec` compiles column decoders.
- Docs home: [README.md](README.md); design notes in [DESIGN.md](DESIGN.md), [COMPRESSION.md](COMPRESSION.md), [CUDF-JIT-DISAGGREGATION.md](CUDF-JIT-DISAGGREGATION.md) and [CUDF-DIALECT-PLAN.md](CUDF-DIALECT-PLAN.md).

## Repository map

| Path | Purpose | Notes |
| --- | --- | --- |
| `include/meld/`, `lib/` | The dialect, its lowerings, codecs, execution and runtime | `include/` holds the public headers that applications may use |
| `lib/Runtime/` | Code compiled plans call rather than carry | Also compiled to device PTX; keep it valid for both host and device |
| `plugins/` | Builtin lowerings and aggregate folds registered through the plugin interface | See `plugins/README.md` |
| `tools/` | `meld-run`, `meld-opt`, `meld-codec` | |
| `test/` | lit regression tests by component | GPU and cuDF tests mostly rerun the CPU plans with a different `--target` |
| `apps/` | Applications built on Meld: SQL via DuckDB, Flight SQL server, Velox and Presto integration, column store | Must use only Meld's public headers; see `apps/README.md` |

Follow [.clang-format](.clang-format) for C++ style.

## Build, test, and verify

- Required tools and versions: CMake 3.22 or later, Ninja, a C++20 compiler, LLVM and MLIR 21 or later, Apache Arrow with Arrow Compute. Optional: CUDA toolkit and driver, cuDF (see [README.md](README.md#building)).

Run these commands from the repository root.

```bash
cmake -G Ninja -B build \
  -DMLIR_DIR=/usr/lib/llvm-21/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
cmake --build build --target check-meld
```

- Expected results or limitations: Configuration reports which of the NVPTX, CUDA and cuDF backends it found. Tests that need a missing backend are reported as unsupported, not failed. Adjust `MLIR_DIR` to the local LLVM installation.

## Contribution workflow

- Check for related issues and pull requests.
- Keep the change focused and preserve unrelated work.
- Run the applicable project checks in [Build, test, and verify](#build-test-and-verify). Report the results, what they verify, and any required checks you could not run, such as GPU or cuDF tests on a machine without those backends.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for disclosure and legal requirements, including DCO sign-off on every commit. Prepare a summary for human review before submission.
- Open or merge pull requests only with authorization from the responsible human. Follow the project's review process and required checks.

## Project guardrails

Agents may, when requested:

- Edit source files.
- Run tests and verification commands.

Do not change unless explicitly instructed:

- CI/CD pipelines or release configuration.
- Files under `.github/`.
- `SECURITY.md`, `LICENSE`, `THIRD-PARTY-NOTICES.md`, or `.env*` files.

Always:

- Follow the applicable guidance in [CONTRIBUTING.md](CONTRIBUTING.md).
- Never commit credentials, API keys, or secrets.
- Push branches or post comments only with authorization from the responsible human.
- Do not invent human approvals or legal sign-offs.
- Do not send private code, data, or credentials to tools not approved for that information.
- Do not add roadmap, support, security, or review-time commitments unless a maintainer has confirmed them.
- Keep README, CONTRIBUTING, SECURITY, and retained support or issue-form guidance consistent when changing public policy or engagement routes.
- Do not disclose security vulnerabilities publicly; follow [SECURITY.md](SECURITY.md).
- Other rules for this project: nothing under `include/`, `lib/` or `tools/` may depend on `apps/`; code adapted from another project must be recorded in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
