# cuDF dialect: plan and open questions

*Working notes for [CUDF-JIT-DISAGGREGATION.md](./CUDF-JIT-DISAGGREGATION.md): the order of
work and what is still undecided. Not part of that document; section numbers below refer to it.*

---

## Sequence

1. **Environment.**
   - **Do:** install libcudf with CUDA 13 NVRTC and nvJitLink.
   - **Exit:** a test program calls `compute_table_jit` on this machine.
2. **Dialect skeleton.**
   - **Do:** the `meld` dialect, and an importer for Meld's current Substrait subset with whole
     function identity and logical scans.
   - **Exit:** the plan corpus passes through it.
3. **CUDA lowering of expressions** (§3.1).
   - **Do:** filter and project fragments to cuDF JIT operations.
   - **Exit:** Q6 runs on the GPU and agrees with the CPU backend; compile and run times are
     recorded.
4. **Placement.**
   - **Do:** hand-pinned fragments, Arrow boundaries (§3.4), and cuDF library calls for the other
     relations (§3.2).
   - **Exit:** `meld-run` executes a plan split across CPU and GPU.
5. **cuDF AST import** (§2.3).
   - **Exit:** trees from a cuDF consumer round-trip through the dialect.
6. **Fused units** (§3.3, §3.5).
   - **Do:** Meld-emitted kernels with Meld's hash tables, through cuDF's cache.
   - **Exit:** a probing pipeline such as TPC-H Q3's runs as one kernel, measured against cuDF's
     `hash_join` and `groupby`.

## Open questions

- Where do fragment boundaries fall by default: at every pipeline breaker, or only where the backend
  changes?
- How much does cuDF's kernel cache, reached through unshipped headers, gain over Meld's own NVRTC
  route with cuDF's installed evaluator headers?
