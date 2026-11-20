# Third-party notices

Meld is licensed under the Apache License, Version 2.0, in [LICENSE](./LICENSE). The files below
contain material from other projects, which remains under the terms its authors released it under.
The full text of the Apache License, Version 2.0 is in [LICENSE](./LICENSE).

## LLVM Project (MLIR)

- **Source:** <https://github.com/llvm/llvm-project>, `mlir/examples/standalone/test/lit.cfg.py`
- **Copyright:** LLVM Project contributors
- **Licence:** Apache License v2.0 with LLVM Exceptions (`Apache-2.0 WITH LLVM-exception`), see
  <https://llvm.org/LICENSE.txt>
- **Used in:** [test/lit.cfg.py](./test/lit.cfg.py), adapted from the MLIR out-of-tree standalone
  example's lit configuration.

The LLVM Exceptions to the Apache 2.0 License:

```text
---- LLVM Exceptions to the Apache 2.0 License ----

As an exception, if, as a result of your compiling your source code, portions
of this Software are embedded into an Object form of such source code, you
may redistribute such embedded portions in such Object form without complying
with the conditions of Sections 4(a), 4(b) and 4(d) of the License.

In addition, if you combine or link compiled forms of this Software with
software that is licensed under the GPLv2 ("Combined Software") and if a
court of competent jurisdiction determines that the patent provision (Section
3), the indemnity provision (Section 9) or other Section of the License
conflicts with the conditions of the GPLv2, you may retroactively and
prospectively choose to deem waived or otherwise exclude such Section(s) of
the License, but only in their entirety and only with respect to the Combined
Software.
```

## Presto

- **Source:** <https://github.com/prestodb/presto>, at commit `91479c2659`
- **Copyright:** Presto contributors
- **Licence:** Apache License, Version 2.0 (`Apache-2.0`)
- **Used in:** [apps/meld-velox/presto/presto-meld.patch](./apps/meld-velox/presto/presto-meld.patch).
  The context lines of the patch are Presto's own, from
  `presto-native-execution/CMakeLists.txt`, `presto-native-execution/presto_cpp/main/CMakeLists.txt`
  and `presto-native-execution/presto_cpp/main/PrestoServer.cpp`. The lines the patch adds are
  Meld's, under Meld's licence.
