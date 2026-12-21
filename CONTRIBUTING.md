# Contributing to Meld

Contributions to Meld are welcome: bug reports, fixes, tests, documentation, and new features. Meld is early and experimental, so its dialect, runtime interfaces and command-line options still change; open an issue before starting a large change so that the approach can be agreed first.

All project participants must follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Contribution scope

Pull requests are accepted for:

- Bug fixes, especially where a backend's answer disagrees with another's.
- New or improved tests under [test/](./test) and the applications' own test directories.
- Documentation fixes and improvements.
- New features and performance work in the dialect, its lowerings, the runtime and the applications under [apps/](./apps).

Open an issue and agree on the approach before starting:

- Changes to the `meld` dialect's operations or types, or to the interface between compiled code and [lib/Runtime](./lib/Runtime).
- New required dependencies, or new applications under [apps/](./apps).
- Large refactors or changes that span several components.

Applications depend only on Meld's public headers and libraries; see [apps/README.md](./apps/README.md) for the rules that keep them apart from Meld itself.

## Reporting bugs and proposing changes

- Report bugs through [GitHub Issues](https://github.com/NVIDIA/meld/issues) using the bug report form. Include reproduction steps, expected and actual behavior, the smallest plan or query that reproduces the problem, the `--target` it ran on, and relevant environment details.
- Propose changes through a [feature request](https://github.com/NVIDIA/meld/issues/new/choose). Describe the problem, intended users, proposed approach, alternatives considered, and expected compatibility or performance impact.
- Questions and support requests also belong in [GitHub Issues](https://github.com/NVIDIA/meld/issues).
- Maintainers triage issues on a best-effort basis; response times vary.

## Development setup

Meld builds out of tree against an installed LLVM and MLIR (21 or later) and Apache Arrow with its compute library, with CMake 3.22 or later, Ninja and a C++20 compiler. On Ubuntu with the `llvm-dev`, `libmlir-dev` and `libarrow-dev` packages:

```bash
cmake -G Ninja -B build \
  -DMLIR_DIR=/usr/lib/llvm-21/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

The GPU and cuDF backends are optional; [README.md](README.md#building) explains how to build with them.

### Tests and checks

Run the regression tests before submitting a pull request:

```bash
cmake --build build --target check-meld
```

Format changed C++ with `clang-format`, using the repository's [.clang-format](./.clang-format).

- Required hardware: none. Tests that need a backend the build lacks (NVPTX, CUDA or cuDF) are reported as unsupported rather than failing. If a change touches GPU or cuDF code and you could not run those tests, say so in the pull request.
- There is no CI on this repository yet; reviewers rely on the validation you report.

## Pull request process

1. Open or find the issue the change addresses, unless it is a small fix.
2. Fork the repository and create a branch from `main`.
3. Keep each pull request focused on one change, with tests for new behavior.
4. Run `check-meld` and report the results in the pull request.
5. Update the documentation when behavior or options change.

Write commit subjects as a short imperative sentence, as in the existing history (for example, "Fold groups by warp on the GPU").

## Legal contribution requirement

Meld uses the Developer Certificate of Origin (DCO). Every commit in a pull request must be signed off.

### Signing off your work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:
  ```bash
  $ git commit -s -m "Add cool feature."
  ```
  This will append the following to your commit message:
  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO (https://developercertificate.org/):

  ```
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this
    license document, but changing it is not allowed.


    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I
        have the right to submit it under the open source license
        indicated in the file; or

    (b) The contribution is based upon previous work that, to the best
        of my knowledge, is covered under an appropriate open source
        license and I have the right under that license to submit that
        work with modifications, whether created in whole or in part
        by me, under the same open source license (unless I am
        permitted to submit under a different license), as indicated
        in the file; or

    (c) The contribution was provided directly to me by some other
        person who certified (a), (b) or (c) and I have not modified
        it.

    (d) I understand and agree that this project and the contribution
        are public and that a record of the contribution (including all
        personal information I submit with it, including my sign-off) is
        maintained indefinitely and may be redistributed consistent with
        this project or the open source license(s) involved.
  ```

## Review process

Pull requests are reviewed by the project maintainers on a best-effort basis; response times vary. If you have not received a response, comment on the pull request to request a status update.

## AI-assisted contributions

AI-assisted contributions are welcome and must meet the same requirements as other contributions.

- **You are responsible:** Review and understand the change before submission. Be able to explain it. For submissions from a bot or agent account, identify the responsible human.
- **Verify correctness:** AI-generated code may contain bugs or security issues. Run the applicable tests and review the diff carefully.
- **No AI-generated sensitive content:** Do not use AI to generate security policies, legal, or license text.
- **Disclose AI assistance:** If you used AI, name the tool and briefly describe what it helped with. Include this note in the pull request description.
- **Own review responses:** Review AI-assisted replies before posting them. You remain responsible for their content and your review decisions.

See [AGENTS.md](AGENTS.md) for instructions for coding agents working in this repository.

## Security issues

Do not report security vulnerabilities through public issues or pull requests. Follow the process in [SECURITY.md](SECURITY.md).
