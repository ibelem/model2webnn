# TODO

## Verification

- [ ] Run generated code for GQA, MHA, RotaryEmbedding, GroupNorm, Skip*LayerNorm and Slice (negative steps) on a real WebNN runtime in Chromium and compare numerics against ONNX Runtime. Only shape/dtype checks have been done so far.
- [ ] Add vitest tests for the operator emitters (mock builder with shape/dtype inference). The repo has no tests yet.
- [ ] Convert a model that contains GroupQueryAttention / MultiHeadAttention (none of the models in `public/models/onnx` do).

## Ops supported by onnx2webnn but not implemented

Source: `reference/rustnn/onnx2webnn/src/onnx/ops/` (not in ORT's WebNN EP).

- [ ] `OneHot` — static comparison/mask decomposition; needs constant `depth`/`values` and a known indices shape.
- [ ] `ReverseSequence` — WebNN `reverse`; only valid when `sequence_lens` is a constant equal to the full axis length, otherwise mark unsupported.
- [ ] `CumProd` — `exp(cumulativeSum(log(x)))`; only correct for positive floats, mark other inputs unsupported.
- [ ] `MatMulBnb4` — packed NF4/FP4 dequantisation, dense fallback loses the low-bit benefit.
- [ ] `MoE` / `QMoE` — dense all-expert lowering (WebNN has no TopK); roughly `num_experts / k` extra compute.
- [ ] `If` — only with constant conditions; needs subgraph support in the parser and constant folding.
- [ ] `Attention` (opset 23) — unsupported in both ORT's WebNN EP and onnx2webnn.

## ORT builders re-checked against `src`

Done (mock-tested for shapes/dtypes; `Einsum` also numerically against brute force; all local ONNX models still convert):

- [x] `matMulNBits_op_builder.cc` — 4-bit and 8-bit paths, default zero points (0x88 / 128), K padding slice, g_idx rejected.
- [x] `gatherBlockQuantized_op_builder.cc` — uint8-packed 4-bit relabeled as uint4 (constant data, last-axis quantize only), default zero points.
- [x] `einsum_op_builder.cc` — rewritten (one or two inputs; diagonal, reduce, transpose, pairwise matmul). Ellipsis and 3+ inputs unsupported.
- [x] `gemm_op_builder.cc` — native `gemm`, 1-D `MatMul`/`MatMulInteger` promotion, per-row/column zero points.
- [x] `conv_op_builder.cc` — conv1d, `ConvTranspose` pads/`outputSizes`, SAME auto_pad. Tolerates unknown input shapes.
- [x] `qdq_op_builder.cc` — already matched (`block_size > 0` is a pass-through there too).
- [x] `dynamicQuantizeLinear_op_builder.cc` — scalar scale/zero_point outputs like ORT when the input rank is known.
- [x] `expand_op_builder.cc` — bidirectional broadcast, 0-sized dims rejected. `split_op_builder.cc` — `num_outputs`, uneven splits.
- [x] `resize_op_builder.cc` — axes inferred from changed dims (NHWC), antialias / exclude_outside / keep_aspect_ratio_policy / modes rejected.
- [x] `lrn_op_builder.cc` — rewritten (pow, transpose, pad, averagePool2d, transpose).
- [x] `gather_op_builder.cc` — kept the ONNX default `axis = 0` (ORT uses 1) with a DEVIATION comment.

Still open:

- [x] int64 on devices without int64 support (GPU): generated `buildGraph` checks `context.opSupportLimits()` and falls back to int32 for int64 inputs/constants/Cast targets/outputs (values clamped to int32); `buildGraph` returns `int64Supported`, and `main()` / the HTML harness use int32 tensors then. Verified with a Node mock context only, not real Chromium.
- [ ] `helper.cc` / `base_op_builder.cc` — per-op `HasSupportedInputs` data-type checks via `opSupportLimits()` (only int64 is handled so far).
- [ ] ConvInteger w_zero_point: ORT reshapes a 1-D per-channel zero point to `[1, C_out, 1, 1]` (looks like an ORT bug); we put it on axis 0 of OIHW.
- [ ] Verify the new Conv/ConvTranspose/Resize/Einsum paths numerically in a real runtime, not just by shape.

## Invalid WebNN calls still emitted

- [ ] TFLite `SHAPE` emits `builder.shape(...)`, which does not exist; resolve it as a constant.
- [ ] Re-grep `src/operators` for any `builder.<method>` or option not in `reference/webnn-spec/webnn.idl.txt`.

## WebNN spec / Chromium follow-ups

- [ ] Spec dropped `deviceType` and added `accelerated`; Chromium still has `deviceType`. Revisit generated `createContext` when Chromium catches up.
- [ ] Spec has no `int4`/`uint4` (Chromium still does); MatMulNBits and DequantizeLinear depend on them. Revisit.
- [ ] Spec adds `bfloat16` and `float8e4m3` (Chromium does not support them); add ONNX/TFLite type mappings once Chromium supports them.

## Housekeeping

- [ ] Rename deviation comments to the `// DEVIATION:` convention from `.github/instructions/ops.instructions.md`.
- [ ] Rebuild `lib/` (`npm run build:lib`) if it is meant to be committed.
- [ ] Decide whether `Round`, `Mod` (signed-integer `fmod=0`) and `Cast`-to-BOOL behaviour needs integration tests.
