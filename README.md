# llvmpipe 25.2.8: guarded PhysicalStorageBuffer load faults on a non-canonical address

A minimal Vulkan compute shader whose `PhysicalStorageBuffer` load is guarded by
a runtime branch. The runner passes `1 << 48`, which is outside the 48-bit
console-style address range, so the load must never execute. On llvmpipe
25.2.8 / LLVM 20.1.2 with `GALLIUM_OVERRIDE_CPU_CAPS=avx` or `sse2`, the JIT
emits the load anyway and the process dies with a general-protection fault.

This is the same class of masked-load fault as
[mesa/mesa#16515](https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16515).

## Versions

- Mesa `25.2.8-0ubuntu0.24.04.5` (lavapipe, `llvmpipe (LLVM 20.1.2, 256 bits)`)
- Vulkan validation layers `1.3.275`
- Vulkan loader from `libvulkan1`
- The runner is Rust 1.88+ with `ash` 0.38

## Reproduce

```
sudo apt-get install -y mesa-vulkan-drivers vulkan-tools libvulkan1
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
GALLIUM_OVERRIDE_CPU_CAPS=avx \
  ./target/release/mesa-llvmpipe-physical-load shader.comp.spv
```

Build first with `cargo build --release`; `run.sh` does both.

On the affected llvmpipe, the process exits with signal 11 (139) before it can
print `dispatch returned`. The runner pushes `1 << 48`, a non-canonical x86-64
address (bit 48 set), which is a general-protection fault rather than a page
fault.

The same binary with `--valid` pushes the output buffer's device address
instead; the guard is true, the load reads zero, and the dispatch completes
with output 0 under the same `GALLIUM_OVERRIDE_CPU_CAPS=avx`. That isolates
the crash to the guarded load, not the runner.

The public CI run
([46881360725](https://github.com/jdominick05/mesa-llvmpipe-physical-load/actions/runs/46881360725),
`ubuntu-24.04`, Mesa `25.2.8-0ubuntu0.24.04.5`, LLVM `20.1.2`, Vulkan
`1.4.318`) reproduces it **3/3**, with the control passing:

| case | result |
|---|---|
| `--valid` control, `avx` | output 0, exit 0 |
| `GALLIUM_OVERRIDE_CPU_CAPS=avx` | SIGSEGV, exit 139 |
| `GALLIUM_OVERRIDE_CPU_CAPS=sse2` | SIGSEGV, exit 139 |
| default caps on the runner | SIGSEGV, exit 139 |

The runner is an **AMD EPYC 9V74** (4 vCPUs, 48-bit physical and virtual
addresses; flags include `avx`, `avx2`, `fma`, but not `avx512f`). llvmpipe's
default caps there report `llvmpipe (LLVM 20.1.2, 256 bits)` — AVX2 — and still
fault. On a machine with AVX512, the full program this was reduced from
(a MUBUF test with the same guarded load) passed 0/300 native runs; it
reproduced 5/5 under `avx` and `sse2`. An RX 7900 XT / AMD proprietary driver
completes with output 0.

The minimal module is the reduction; it assembles and passes
`spirv-val --target-env vulkan1.3`, and runs on the AMD driver.

## What the shader does

```
%addr = OpLoad %u64 from the push constant
%ok   = OpULessThan %bool %addr, 2^48
OpSelectionMerge %merge None
OpBranchConditional %ok %load %merge
%load:
  %ptr = OpConvertUToPtr %uint_ptr_psb %addr
  %val = OpLoad %uint %ptr Aligned 4
%merge:
  %phi = OpPhi %uint 0 %entry %val %load
  OpStore %out %phi
```

The runner supplies `1 << 48`; `%ok` is false at runtime, so the load is not
executed. The guard is a real control dependency; `spirv-val` accepts the
module.

## Contents

- `shader.comp.spvasm` — SPIR-V assembly
- `shader.comp.spv` — assembled module
- `src/main.rs`, `Cargo.toml` — the minimal Vulkan runner
- `run.sh` — build and run

No game data, no engine code, no title-specific content. The shader and runner
are standalone.
