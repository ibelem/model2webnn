// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/rotaryEmbedding_op_builder.cc
// ONNX / com.microsoft RotaryEmbedding → split/concat/mul/add decomposition (see attention_helper.ts).

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { applyRotaryEmbedding, emitUnsupported, hasInput, staticShape } from './attention_helper.js';

// ONNX domain: (X, cos_cache, sin_cache, position_ids?); com.microsoft: (input, position_ids, cos_cache, sin_cache).
function isOnnxDomain(node: NodeIR, emitter: CodeEmitter): boolean {
  if (node.domain !== undefined) return node.domain === '' || node.domain === 'ai.onnx';
  const type = emitter.tensorDataType(node.inputs[1]);
  return type !== 'int32' && type !== 'int64';
}

function emitRotaryEmbedding(node: NodeIR, emitter: CodeEmitter): void {
  const onnxDomain = isOnnxDomain(node, emitter);
  const cosIdx = onnxDomain ? 1 : 2;
  const sinIdx = onnxDomain ? 2 : 3;
  const posIdx = onnxDomain ? 3 : 1;

  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') {
    return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  }

  const inputShape = staticShape(emitter, node.inputs[0]);
  const cosShape = staticShape(emitter, node.inputs[cosIdx]);
  if (!inputShape || !cosShape) return emitUnsupported(node, emitter, 'input and cos_cache shapes must be static');

  const hasPositionIds = hasInput(node, posIdx);
  let positionIdsIsOffset = false;
  let posBatch = 1;
  if (hasPositionIds) {
    const posShape = staticShape(emitter, node.inputs[posIdx]);
    if (!posShape) return emitUnsupported(node, emitter, 'position_ids shape must be static');
    // A 1D position_ids is the start offset of each sequence.
    positionIdsIsOffset = posShape.length === 1;
    posBatch = posShape[0];
  }

  const interleaved = Number(node.attributes.interleaved ?? 0) !== 0;
  let numHeads = Number(node.attributes.num_heads ?? 0);
  let rotaryEmbeddingDim = Number(node.attributes.rotary_embedding_dim ?? 0);

  // 3D [B, S, hidden] or 4D [B, N, S, H]
  const is4d = inputShape.length === 4;
  const batchSize = inputShape[0];
  let sequenceLength: number;
  let headSize: number;
  if (is4d) {
    numHeads = inputShape[1];
    sequenceLength = inputShape[2];
    headSize = inputShape[3];
  } else {
    sequenceLength = inputShape[1];
    const hiddenSize = inputShape[2];
    if (onnxDomain) {
      if (!numHeads) return emitUnsupported(node, emitter, 'num_heads is required for 3D input');
      headSize = hiddenSize / numHeads;
    } else if (numHeads === 0) {
      headSize = cosShape[1] * 2;
      numHeads = hiddenSize / headSize;
    } else {
      headSize = hiddenSize / numHeads;
    }
  }
  if (rotaryEmbeddingDim === 0) rotaryEmbeddingDim = headSize;

  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  emitter.comment('RotaryEmbedding');

  // Bring input to [B, S, N, H] so it broadcasts with the gathered cos/sin.
  const prepared = `${output}_input`;
  if (is4d) {
    emitter.line(`const ${prepared} = builder.transpose(${input}, { permutation: [0, 2, 1, 3] });`);
  } else {
    emitter.line(`const ${prepared} = builder.reshape(${input}, [${batchSize}, ${sequenceLength}, ${numHeads}, ${headSize}]);`);
  }

  const rotated = applyRotaryEmbedding(emitter, {
    prefix: output,
    input: prepared,
    cosCache: emitter.ref(node.inputs[cosIdx]),
    sinCache: emitter.ref(node.inputs[sinIdx]),
    positionIds: hasPositionIds ? emitter.ref(node.inputs[posIdx]) : undefined,
    positionIdsDataType: hasPositionIds ? (emitter.tensorDataType(node.inputs[posIdx]) ?? 'int64') : 'int64',
    positionIdsIsOffset,
    cosSinBatch: hasPositionIds && !positionIdsIsOffset ? posBatch : 1,
    dataType,
    batchSize,
    sequenceLength,
    numHeads,
    headSize,
    rotaryEmbeddingDim,
    interleaved,
  });

  if (is4d) {
    // {0, 2, 1, 3} is its own inverse
    emitter.line(`const ${output} = builder.transpose(${rotated}, { permutation: [0, 2, 1, 3] });`);
  } else {
    emitter.line(`const ${output} = builder.reshape(${rotated}, [${inputShape.join(', ')}]);`);
  }
}

registerOnnxOp('RotaryEmbedding', emitRotaryEmbedding);
