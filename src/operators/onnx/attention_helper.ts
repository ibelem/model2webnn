// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/attention_helper.h
// Shared decompositions for RotaryEmbedding, MultiHeadAttention and GroupQueryAttention.

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';

export function hasInput(node: NodeIR, index: number): boolean {
  return node.inputs.length > index && node.inputs[index] !== '';
}

export function hasOutput(node: NodeIR, index: number): boolean {
  return node.outputs.length > index && node.outputs[index] !== '';
}

/** Fully static shape of a tensor, or null if unknown / dynamic. */
export function staticShape(emitter: CodeEmitter, tensorName: string): number[] | null {
  const shape = emitter.tensorShape(tensorName);
  if (!shape || !shape.every((d) => typeof d === 'number')) return null;
  return shape as number[];
}

/** Mark all outputs dead so downstream ops are skipped (same convention as ops without an emitter). */
export function emitUnsupported(node: NodeIR, emitter: CodeEmitter, reason: string): void {
  emitter.comment(`UNSUPPORTED: ${node.opType} — ${reason}`);
  for (const out of node.outputs) {
    if (out === '') continue;
    emitter.markDead(out);
    emitter.line(`const ${emitter.declare(out)} = undefined; // unsupported`);
  }
}

export function typedArrayLiteral(dataType: string, values: number[]): string {
  switch (dataType) {
    case 'float32': return `new Float32Array([${values.join(', ')}])`;
    case 'float16': return `new Float16Array([${values.join(', ')}])`;
    case 'int32': return `new Int32Array([${values.join(', ')}])`;
    case 'int64': return `new BigInt64Array([${values.map((v) => `${v}n`).join(', ')}])`;
    case 'uint64': return `new BigUint64Array([${values.map((v) => `${v}n`).join(', ')}])`;
    case 'int8': return `new Int8Array([${values.join(', ')}])`;
    case 'uint8': return `new Uint8Array([${values.join(', ')}])`;
    case 'uint32': return `new Uint32Array([${values.join(', ')}])`;
    default: throw new Error(`Unsupported constant data type: ${dataType}`);
  }
}

/** Emit `const name = builder.constant(...)` with a literal value list. */
export function emitConstant(
  emitter: CodeEmitter,
  name: string,
  dataType: string,
  shape: number[],
  values: number[],
): void {
  emitter.line(
    `const ${name} = builder.constant({ dataType: '${dataType}', shape: [${shape.join(', ')}] }, ${typedArrayLiteral(dataType, values)});`,
  );
}

export interface RotaryEmbeddingParams {
  prefix: string;
  input: string; // [B, S, N, H]
  cosCache: string; // [max_S, rotaryDim / 2]
  sinCache: string;
  positionIds?: string; // undefined → slice the caches to the first S rows
  positionIdsDataType: string;
  positionIdsIsOffset: boolean;
  // Batch dim of the gathered cos/sin; ORT always uses batchSize, 1 broadcasts when positions are shared.
  cosSinBatch: number;
  dataType: string; // float32 | float16
  batchSize: number;
  sequenceLength: number;
  numHeads: number;
  headSize: number;
  rotaryEmbeddingDim: number;
  interleaved: boolean;
}

/** ApplyRotaryEmbedding(); returns the variable holding the [B, S, N, H] result. */
export function applyRotaryEmbedding(emitter: CodeEmitter, p: RotaryEmbeddingParams): string {
  const { prefix, batchSize: B, sequenceLength: S, numHeads: N, headSize, rotaryEmbeddingDim: rotDim } = p;
  const half = rotDim / 2;
  const v = (suffix: string) => `${prefix}_rotary_${suffix}`;

  // Rotate only the first rotDim channels when partial.
  let partial0 = p.input;
  let partial1: string | undefined;
  if (headSize > rotDim) {
    const split = v('split_input');
    emitter.line(`const ${split} = builder.split(${p.input}, [${rotDim}, ${headSize - rotDim}], { axis: 3 });`);
    partial0 = `${split}[0]`;
    partial1 = `${split}[1]`;
  }

  const splitAxis = p.interleaved ? 4 : 3;
  const reshapedShape = p.interleaved ? [B, S, N, half, 2] : [B, S, N, 2, half];
  const reshaped = v('partial_input0');
  emitter.line(`const ${reshaped} = builder.reshape(${partial0}, [${reshapedShape.join(', ')}]);`);

  const halves = v('halves');
  emitter.line(`const ${halves} = builder.split(${reshaped}, 2, { axis: ${splitAxis} });`);
  const swapped = v('swapped');
  emitter.line(`const ${swapped} = builder.concat([${halves}[1], ${halves}[0]], ${splitAxis});`);

  let gatherIds = p.positionIds;
  if (p.positionIds !== undefined && p.positionIdsIsOffset) {
    const range = v('position_ids_range');
    emitConstant(emitter, range, p.positionIdsDataType, [1, S], Array.from({ length: S }, (_, i) => i));
    gatherIds = v('position_ids');
    emitter.line(`const ${gatherIds} = builder.add(${p.positionIds}, ${range});`);
  }

  let cos = p.cosCache;
  let sin = p.sinCache;
  if (gatherIds !== undefined) {
    cos = v('gather_cos');
    sin = v('gather_sin');
    emitter.line(`const ${cos} = builder.gather(${p.cosCache}, ${gatherIds}, { axis: 0 });`);
    emitter.line(`const ${sin} = builder.gather(${p.sinCache}, ${gatherIds}, { axis: 0 });`);
  } else {
    cos = v('slice_cos');
    sin = v('slice_sin');
    emitter.line(`const ${cos} = builder.slice(${p.cosCache}, [0, 0], [${S}, ${half}]);`);
    emitter.line(`const ${sin} = builder.slice(${p.sinCache}, [0, 0], [${S}, ${half}]);`);
  }

  const cosSinShape = p.interleaved ? [p.cosSinBatch, S, 1, half, 1] : [p.cosSinBatch, S, 1, 1, half];
  const cosR = v('reshape_cos');
  const sinR = v('reshape_sin');
  emitter.line(`const ${cosR} = builder.reshape(${cos}, [${cosSinShape.join(', ')}]);`);
  emitter.line(`const ${sinR} = builder.reshape(${sin}, [${cosSinShape.join(', ')}]);`);

  const mulCos = v('mul_cos');
  const mulSin = v('mul_sin');
  emitter.line(`const ${mulCos} = builder.mul(${reshaped}, ${cosR});`);
  emitter.line(`const ${mulSin} = builder.mul(${swapped}, ${sinR});`);

  const sign = v('sign');
  emitConstant(emitter, sign, p.dataType, p.interleaved ? [1, 1, 1, 2] : [1, 1, 2, 1], [-1, 1]);
  const mulSign = v('mul_sign');
  emitter.line(`const ${mulSign} = builder.mul(${mulSin}, ${sign});`);

  const outShape = `[${B}, ${S}, ${N}, ${rotDim}]`;
  const cosOut = v('cos_out');
  const sinOut = v('sin_out');
  emitter.line(`const ${cosOut} = builder.reshape(${mulCos}, ${outShape});`);
  emitter.line(`const ${sinOut} = builder.reshape(${mulSign}, ${outShape});`);

  const added = v('add');
  emitter.line(`const ${added} = builder.add(${cosOut}, ${sinOut});`);

  if (partial1 === undefined) return added;
  const joined = v('concat_back');
  emitter.line(`const ${joined} = builder.concat([${added}, ${partial1}], 3);`);
  return joined;
}

/**
 * ScaledDotProductAttention(); query [B,N,S,H], key [B,N,H,kvS] (already transposed), value [B,N,kvS,H].
 * Returns the variable holding the result reshaped to reshapeOutputShape.
 */
export function scaledDotProductAttention(
  emitter: CodeEmitter,
  prefix: string,
  query: string,
  key: string,
  value: string,
  scale: string,
  attnMask: string | undefined,
  reshapeOutputShape: number[],
): string {
  const v = (suffix: string) => `${prefix}_sdpa_${suffix}`;

  const qk = v('qk');
  emitter.line(`const ${qk} = builder.matmul(${query}, ${key});`);
  const scaled = v('scaled');
  emitter.line(`const ${scaled} = builder.mul(${qk}, ${scale});`);

  let softmaxInput = scaled;
  if (attnMask !== undefined) {
    softmaxInput = v('masked');
    emitter.line(`const ${softmaxInput} = builder.add(${scaled}, ${attnMask});`);
  }

  const probs = v('softmax');
  emitter.line(`const ${probs} = builder.softmax(${softmaxInput}, 3);`);
  const attn = v('qkv');
  emitter.line(`const ${attn} = builder.matmul(${probs}, ${value});`);
  const transposed = v('transpose');
  emitter.line(`const ${transposed} = builder.transpose(${attn}, { permutation: [0, 2, 1, 3] });`);
  const out = v('reshape');
  emitter.line(`const ${out} = builder.reshape(${transposed}, [${reshapeOutputShape.join(', ')}]);`);
  return out;
}
