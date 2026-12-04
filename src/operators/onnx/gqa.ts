// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/gqa_op_builder.cc
// ONNX GroupQueryAttention → [split packed QKV] → [rotary] → scatterND KV cache → expand KV groups
// → causal mask → ScaledDotProductAttention.
// Inputs: 0 query, 1 key, 2 value, 3 past_key, 4 past_value, 5 seqlens_k, 6 total_sequence_length (constant),
//         7 cos_cache, 8 sin_cache, 9 position_ids, 10 attention_bias*, 11 head_sink*, 16 query_seqlens*
// (* unsupported)

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import {
  applyRotaryEmbedding,
  emitConstant,
  emitUnsupported,
  hasInput,
  scaledDotProductAttention,
  staticShape,
} from './attention_helper.js';

function emitGQA(node: NodeIR, emitter: CodeEmitter): void {
  const numHeads = Number(node.attributes.num_heads ?? 0);
  const kvNumHeads = Number(node.attributes.kv_num_heads ?? 0);
  if (!numHeads || !kvNumHeads || numHeads % kvNumHeads !== 0) {
    return emitUnsupported(node, emitter, 'num_heads must be a multiple of kv_num_heads');
  }
  if (Number(node.attributes.causal ?? 1) !== 1) return emitUnsupported(node, emitter, 'only causal=1 is supported');
  // ORT ignores these inputs; skipping them silently would produce wrong results.
  for (const i of [10, 11, 16]) {
    if (hasInput(node, i)) return emitUnsupported(node, emitter, `input ${i} (attention_bias, head_sink, query_seqlens) is not supported`);
  }

  const localWindowSize = Number(node.attributes.local_window_size ?? -1);
  const doRotary = Number(node.attributes.do_rotary ?? 0) !== 0;
  const rotaryInterleaved = Number(node.attributes.rotary_interleaved ?? 0) !== 0;

  const hasKey = hasInput(node, 1);
  const hasPast = hasInput(node, 3);
  if (hasKey !== hasInput(node, 2)) return emitUnsupported(node, emitter, 'key and value must both be present or absent');
  if (hasPast !== hasInput(node, 4)) return emitUnsupported(node, emitter, 'past_key and past_value must both be present or absent');
  if (!hasInput(node, 5)) return emitUnsupported(node, emitter, 'seqlens_k is required');
  if (doRotary && !(hasInput(node, 7) && hasInput(node, 8))) {
    return emitUnsupported(node, emitter, 'cos_cache and sin_cache are required when do_rotary is set');
  }
  if (node.outputs.length !== 3) return emitUnsupported(node, emitter, 'three outputs are required');

  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') {
    return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  }

  const qShape = staticShape(emitter, node.inputs[0]);
  if (!qShape || qShape.length !== 3) return emitUnsupported(node, emitter, 'query must have a static [B, S, W] shape');
  const pastShape = hasPast ? staticShape(emitter, node.inputs[3]) : null;
  if (hasPast && (!pastShape || pastShape.length !== 4)) {
    return emitUnsupported(node, emitter, 'past_key must have a static [B, N, P, H] shape');
  }
  const cosShape = doRotary ? staticShape(emitter, node.inputs[7]) : null;
  if (doRotary && (!cosShape || cosShape.length !== 2)) {
    return emitUnsupported(node, emitter, 'cos_cache must have a static [max_S, rotary_dim / 2] shape');
  }

  const batchSize = qShape[0];
  const seqLen = qShape[1];
  let hiddenSize: number;
  let headSize: number;
  if (hasKey) {
    hiddenSize = qShape[2];
    headSize = hiddenSize / numHeads;
  } else {
    // packed QKV: W = (N + 2 * kvN) * H
    headSize = qShape[2] / (numHeads + 2 * kvNumHeads);
    hiddenSize = numHeads * headSize;
  }
  const kvHiddenSize = kvNumHeads * headSize;
  const pastSeqLen = pastShape ? pastShape[2] : 0;
  // Without past, the sequence is the prompt itself; with past, the cache length.
  const totalSeqLen = hasPast ? pastSeqLen : seqLen;
  const groupSize = numHeads / kvNumHeads;
  const scale = Number(node.attributes.scale ?? 1 / Math.sqrt(headSize));

  const presentKeyOut = emitter.declare(node.outputs[1]);
  const presentValueOut = emitter.declare(node.outputs[2]);
  const output = emitter.declare(node.outputs[0]);
  const v = (suffix: string) => `${output}_${suffix}`;
  const seqlensK = emitter.ref(node.inputs[5]);
  emitter.comment(`GroupQueryAttention — num_heads=${numHeads}, kv_num_heads=${kvNumHeads}, group_size=${groupSize}`);

  let queryVar = emitter.ref(node.inputs[0]);
  let keyVar = hasKey ? emitter.ref(node.inputs[1]) : '';
  let valueVar = hasKey ? emitter.ref(node.inputs[2]) : '';

  if (!hasKey) {
    const packed = v('packed_qkv');
    emitter.line(`const ${packed} = builder.split(${queryVar}, [${hiddenSize}, ${kvHiddenSize}, ${kvHiddenSize}], { axis: 2 });`);
    queryVar = `${packed}[0]`;
    keyVar = `${packed}[1]`;
    valueVar = `${packed}[2]`;
  }

  // Per-batch start position of the new tokens: seqlens_k when decoding, 0 when prefilling.
  // ORT picks it at runtime with where(); seqLen is static, so choose here. int32 matches seqlens_k (ORT casts to int64 if supported).
  const positionCol = v('position_col');
  if (seqLen === 1) {
    emitter.line(`const ${positionCol} = builder.reshape(${seqlensK}, [${batchSize}, 1]);`);
  } else {
    emitConstant(emitter, positionCol, 'int32', [1, 1], [0]);
  }
  const positionColBatch = seqLen === 1 ? batchSize : 1;

  if (doRotary) {
    const rotaryEmbeddingDim = cosShape![1] * 2;
    const hasPositionIds = hasInput(node, 9);
    const rotaryCommon = {
      cosCache: emitter.ref(node.inputs[7]),
      sinCache: emitter.ref(node.inputs[8]),
      positionIds: hasPositionIds ? emitter.ref(node.inputs[9]) : positionCol,
      positionIdsDataType: hasPositionIds ? (emitter.tensorDataType(node.inputs[9]) ?? 'int64') : 'int32',
      positionIdsIsOffset: !hasPositionIds,
      cosSinBatch: hasPositionIds ? batchSize : positionColBatch,
      dataType,
      batchSize,
      sequenceLength: seqLen,
      headSize,
      rotaryEmbeddingDim,
      interleaved: rotaryInterleaved,
    };

    const qRot = v('q_for_rotary');
    emitter.line(`const ${qRot} = builder.reshape(${queryVar}, [${batchSize}, ${seqLen}, ${numHeads}, ${headSize}]);`);
    const qRotated = applyRotaryEmbedding(emitter, { ...rotaryCommon, prefix: v('q'), input: qRot, numHeads });
    queryVar = v('q_after_rotary');
    emitter.line(`const ${queryVar} = builder.reshape(${qRotated}, [${batchSize}, ${seqLen}, ${hiddenSize}]);`);

    const kRot = v('k_for_rotary');
    emitter.line(`const ${kRot} = builder.reshape(${keyVar}, [${batchSize}, ${seqLen}, ${kvNumHeads}, ${headSize}]);`);
    const kRotated = applyRotaryEmbedding(emitter, { ...rotaryCommon, prefix: v('k'), input: kRot, numHeads: kvNumHeads });
    keyVar = v('k_after_rotary');
    emitter.line(`const ${keyVar} = builder.reshape(${kRotated}, [${batchSize}, ${seqLen}, ${kvHiddenSize}]);`);
  }

  // query → reshape(B,S,N,H) → transpose(B,N,S,H)
  const qReshaped = v('q_r');
  const newQuery = v('q_t');
  emitter.line(`const ${qReshaped} = builder.reshape(${queryVar}, [${batchSize}, ${seqLen}, ${numHeads}, ${headSize}]);`);
  emitter.line(`const ${newQuery} = builder.transpose(${qReshaped}, { permutation: [0, 2, 1, 3] });`);

  const kvShape = `[${batchSize}, ${seqLen}, ${kvNumHeads}, ${headSize}]`;
  const keyForScatter = v('k_r');
  const valueForScatter = v('v_r');
  emitter.line(`const ${keyForScatter} = builder.reshape(${keyVar}, ${kvShape});`);
  emitter.line(`const ${valueForScatter} = builder.reshape(${valueVar}, ${kvShape});`);

  let presentKey: string;
  let presentValue: string;
  if (hasPast) {
    // scatter_indices [B, S, kvN, 3] = (batch, kv_head, position) — built b-major so updates [B, S, kvN, H] line up.
    const count = batchSize * seqLen * kvNumHeads;
    const left = v('scatter_left');
    const right = v('scatter_right');
    emitter.line(`const ${left}_data = new Int32Array(${count * 2});`);
    emitter.line(`const ${right}_data = new Int32Array(${count});`);
    emitter.line(
      `for (let b = 0, k = 0; b < ${batchSize}; ++b) for (let s = 0; s < ${seqLen}; ++s) for (let n = 0; n < ${kvNumHeads}; ++n, ++k) { ${left}_data[2 * k] = b; ${left}_data[2 * k + 1] = n; ${right}_data[k] = s; }`,
    );
    emitter.line(`const ${left} = builder.constant({ dataType: 'int32', shape: [${count}, 2] }, ${left}_data);`);
    emitter.line(`const ${right}_const = builder.constant({ dataType: 'int32', shape: [${batchSize}, ${seqLen * kvNumHeads}] }, ${right}_data);`);
    emitter.line(`const ${right}_pos = builder.add(${right}_const, ${positionCol});`);
    emitter.line(`const ${right} = builder.reshape(${right}_pos, [${count}, 1]);`);
    const preIndices = v('scatter_pre_indices');
    const scatterIndices = v('scatter_indices');
    emitter.line(`const ${preIndices} = builder.concat([${left}, ${right}], 1);`);
    emitter.line(`const ${scatterIndices} = builder.reshape(${preIndices}, [${batchSize}, ${seqLen}, ${kvNumHeads}, 3]);`);

    presentKey = v('present_key');
    presentValue = v('present_value');
    emitter.line(`const ${presentKey} = builder.scatterND(${emitter.ref(node.inputs[3])}, ${scatterIndices}, ${keyForScatter});`);
    emitter.line(`const ${presentValue} = builder.scatterND(${emitter.ref(node.inputs[4])}, ${scatterIndices}, ${valueForScatter});`);
  } else {
    // First token: key/value → BNSH
    presentKey = v('present_key');
    presentValue = v('present_value');
    emitter.line(`const ${presentKey} = builder.transpose(${keyForScatter}, { permutation: [0, 2, 1, 3] });`);
    emitter.line(`const ${presentValue} = builder.transpose(${valueForScatter}, { permutation: [0, 2, 1, 3] });`);
  }

  let trueKey = presentKey;
  let trueValue = presentValue;
  if (groupSize !== 1) {
    // (B,kvN,P,H) → (B,kvN,1,P,H) → (B,kvN,G,P,H) → (B,N,P,H)
    const shape1 = `[${batchSize}, ${kvNumHeads}, 1, ${totalSeqLen}, ${headSize}]`;
    const shape2 = `[${batchSize}, ${kvNumHeads}, ${groupSize}, ${totalSeqLen}, ${headSize}]`;
    const shape3 = `[${batchSize}, ${numHeads}, ${totalSeqLen}, ${headSize}]`;
    for (const [name, src] of [['true_key', presentKey], ['true_value', presentValue]] as const) {
      emitter.line(`const ${v(name)}_r1 = builder.reshape(${src}, ${shape1});`);
      emitter.line(`const ${v(name)}_exp = builder.expand(${v(name)}_r1, ${shape2});`);
      emitter.line(`const ${v(name)} = builder.reshape(${v(name)}_exp, ${shape3});`);
    }
    trueKey = v('true_key');
    trueValue = v('true_value');
  }

  const keyT = v('true_key_t');
  emitter.line(`const ${keyT} = builder.transpose(${trueKey}, { permutation: [0, 1, 3, 2] });`);

  const scaleConst = v('scale');
  emitConstant(emitter, scaleConst, dataType, [1], [scale]);

  // Causal mask [B, N, S, P]: position j is visible to query i when j <= i + start_position.
  const ones = v('mask_ones');
  const onesExpanded = v('mask_ones_expand');
  const keyIndex = v('mask_key_index');
  emitConstant(emitter, ones, 'int32', [1], [1]);
  emitter.line(`const ${onesExpanded} = builder.expand(${ones}, [${batchSize}, ${numHeads}, ${seqLen}, ${totalSeqLen}]);`);
  emitter.line(`const ${keyIndex} = builder.cumulativeSum(${onesExpanded}, 3, { exclusive: true });`);

  const queryRange = v('mask_query_range');
  const queryLimit = v('mask_query_limit');
  const queryLimitR = v('mask_query_limit_r');
  emitConstant(emitter, queryRange, 'int32', [1, seqLen], Array.from({ length: seqLen }, (_, i) => i + 1));
  emitter.line(`const ${queryLimit} = builder.add(${queryRange}, ${positionCol});`);
  emitter.line(`const ${queryLimitR} = builder.reshape(${queryLimit}, [${positionColBatch}, 1, ${seqLen}, 1]);`);

  const cond1 = v('mask_cond1');
  emitter.line(`const ${cond1} = builder.lesser(${keyIndex}, ${queryLimitR});`);

  let condition = cond1;
  if (localWindowSize !== -1) {
    // Sliding window: keep only the last local_window_size visible positions.
    const cond1Int = v('mask_cond1_int');
    const distance = v('mask_distance');
    const window = v('mask_window');
    const cond2 = v('mask_cond2');
    condition = v('mask_cond');
    emitter.line(`const ${cond1Int} = builder.cast(${cond1}, 'int32');`);
    emitter.line(`const ${distance} = builder.cumulativeSum(${cond1Int}, 3, { exclusive: true, reversed: true });`);
    emitConstant(emitter, window, 'int32', [1], [localWindowSize]);
    emitter.line(`const ${cond2} = builder.lesser(${distance}, ${window});`);
    emitter.line(`const ${condition} = builder.logicalAnd(${cond1}, ${cond2});`);
  }

  // Masked positions get the minimum finite value (float16's when applicable) so softmax → 0.
  const zero = v('mask_zero');
  const minValue = v('mask_min');
  const attnMask = v('attn_mask');
  emitConstant(emitter, zero, dataType, [1], [0]);
  emitConstant(emitter, minValue, dataType, [1], [dataType === 'float16' ? -65504 : -3.4028234663852886e+38]);
  emitter.line(`const ${attnMask} = builder.where(${condition}, ${zero}, ${minValue});`);

  const result = scaledDotProductAttention(
    emitter, output, newQuery, keyT, trueValue, scaleConst, attnMask,
    [batchSize, seqLen, hiddenSize],
  );
  emitter.line(`const ${output} = ${result};`);
  emitter.line(`const ${presentKeyOut} = ${presentKey};`);
  emitter.line(`const ${presentValueOut} = ${presentValue};`);
}

registerOnnxOp('GroupQueryAttention', emitGQA);
