// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/mha_op_builder.cc
// ONNX MultiHeadAttention → reshape/transpose/concat + ScaledDotProductAttention decomposition.
// Inputs: 0 query, 1 key, 2 value, 3 bias*, 4 key_padding_mask*, 5 attention_bias, 6 past_key, 7 past_value
// (* unsupported, as in ORT)

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import {
  emitConstant,
  emitUnsupported,
  hasInput,
  hasOutput,
  scaledDotProductAttention,
  staticShape,
} from './attention_helper.js';

function emitMHA(node: NodeIR, emitter: CodeEmitter): void {
  const numHeads = Number(node.attributes.num_heads ?? 0);
  if (!numHeads) return emitUnsupported(node, emitter, 'attribute num_heads is required');

  for (const i of [3, 4, 8, 9]) {
    if (hasInput(node, i)) {
      return emitUnsupported(node, emitter, `input ${i} (bias, key_padding_mask, past_sequence_length, cache_indirection) is not supported`);
    }
  }
  if (hasOutput(node, 3)) return emitUnsupported(node, emitter, 'output qk is not supported');
  if (hasOutput(node, 1) !== hasOutput(node, 2)) {
    return emitUnsupported(node, emitter, 'present_key and present_value must appear together');
  }

  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') {
    return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  }

  const qShape = staticShape(emitter, node.inputs[0]);
  if (!qShape) return emitUnsupported(node, emitter, 'query shape must be static');

  const output = emitter.declare(node.outputs[0]);
  let queryVar = emitter.ref(node.inputs[0]);
  let keyVar = '';
  let valueVar = '';
  let hiddenSize: number;
  let headSize: number;
  let kvSequenceLength: number;
  let kReshapeSkip = false;
  let vReshapeSkip = false;

  if (qShape.length === 3) {
    // query [B, S, hidden]
    hiddenSize = qShape[2];
    headSize = hiddenSize / numHeads;
    if (!hasInput(node, 1)) return emitUnsupported(node, emitter, 'key is required when query is 3D');
    const kShape = staticShape(emitter, node.inputs[1]);
    if (!kShape) return emitUnsupported(node, emitter, 'key shape must be static');
    keyVar = emitter.ref(node.inputs[1]);

    if (kShape.length === 5) {
      // packed KV [B, kvS, N, 2, H]
      kvSequenceLength = kShape[1];
      const kvSplit = `${output}_kv_split`;
      emitter.line(`const ${kvSplit} = builder.split(${keyVar}, 2, { axis: 3 });`);
      keyVar = `${kvSplit}[0]`;
      valueVar = `${kvSplit}[1]`;
    } else {
      if (kShape.length === 3) {
        kvSequenceLength = kShape[1];
      } else {
        // key is past_key [B, N, kvS, H]
        kvSequenceLength = kShape[2];
        kReshapeSkip = true;
      }
      if (!hasInput(node, 2)) return emitUnsupported(node, emitter, 'value is required');
      const vShape = staticShape(emitter, node.inputs[2]);
      if (!vShape) return emitUnsupported(node, emitter, 'value shape must be static');
      valueVar = emitter.ref(node.inputs[2]);
      vReshapeSkip = vShape.length !== 3;
    }
  } else {
    // packed QKV [B, S, N, 3, H]
    // ORT reads shape[2] (= num_heads) as the kv length; kv length equals S for packed QKV.
    kvSequenceLength = qShape[1];
    headSize = qShape[4];
    hiddenSize = numHeads * headSize;
    const qkvSplit = `${output}_qkv_split`;
    emitter.line(`const ${qkvSplit} = builder.split(${queryVar}, 3, { axis: 3 });`);
    queryVar = `${qkvSplit}[0]`;
    keyVar = `${qkvSplit}[1]`;
    valueVar = `${qkvSplit}[2]`;
  }

  const batchSize = qShape[0];
  const sequenceLength = qShape[1];
  const scale = Number(node.attributes.scale ?? 1 / Math.sqrt(headSize));
  const qReshapeShape = `[${batchSize}, ${sequenceLength}, ${numHeads}, ${headSize}]`;
  const kvReshapeShape = `[${batchSize}, ${kvSequenceLength}, ${numHeads}, ${headSize}]`;

  // query → reshape(B,S,N,H) → transpose(B,N,S,H)
  const qReshaped = `${output}_q_r`;
  const newQuery = `${output}_q_t`;
  emitter.line(`const ${qReshaped} = builder.reshape(${queryVar}, ${qReshapeShape});`);
  emitter.line(`const ${newQuery} = builder.transpose(${qReshaped}, { permutation: [0, 2, 1, 3] });`);

  let presentKey = keyVar;
  if (!kReshapeSkip) {
    const kReshaped = `${output}_k_r`;
    presentKey = `${output}_present_key`;
    emitter.line(`const ${kReshaped} = builder.reshape(${keyVar}, ${kvReshapeShape});`);
    emitter.line(`const ${presentKey}_t = builder.transpose(${kReshaped}, { permutation: [0, 2, 1, 3] });`);
    if (hasInput(node, 6)) {
      emitter.line(`const ${presentKey} = builder.concat([${emitter.ref(node.inputs[6])}, ${presentKey}_t], 2);`);
    } else {
      emitter.line(`const ${presentKey} = ${presentKey}_t;`);
    }
  }
  const newKey = `${output}_k_tt`;
  emitter.line(`const ${newKey} = builder.transpose(${presentKey}, { permutation: [0, 1, 3, 2] });`);

  let presentValue = valueVar;
  if (!vReshapeSkip) {
    const vReshaped = `${output}_v_r`;
    presentValue = `${output}_present_value`;
    emitter.line(`const ${vReshaped} = builder.reshape(${valueVar}, ${kvReshapeShape});`);
    emitter.line(`const ${presentValue}_t = builder.transpose(${vReshaped}, { permutation: [0, 2, 1, 3] });`);
    if (hasInput(node, 7)) {
      emitter.line(`const ${presentValue} = builder.concat([${emitter.ref(node.inputs[7])}, ${presentValue}_t], 2);`);
    } else {
      emitter.line(`const ${presentValue} = ${presentValue}_t;`);
    }
  }

  const scaleConst = `${output}_scale`;
  emitConstant(emitter, scaleConst, dataType, [1], [scale]);

  const attentionBias = hasInput(node, 5) ? emitter.ref(node.inputs[5]) : undefined;
  const result = scaledDotProductAttention(
    emitter, output, newQuery, newKey, presentValue, scaleConst, attentionBias,
    [batchSize, sequenceLength, hiddenSize],
  );
  emitter.line(`const ${output} = ${result};`);

  if (hasOutput(node, 1)) emitter.line(`const ${emitter.declare(node.outputs[1])} = ${presentKey};`);
  if (hasOutput(node, 2)) emitter.line(`const ${emitter.declare(node.outputs[2])} = ${presentValue};`);
}

registerOnnxOp('MultiHeadAttention', emitMHA);
