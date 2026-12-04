// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/normalization_op_builder.cc,
//              group_norm_op_builder.cc, lpNormalization_op_builder.cc
// Maps: BatchNormalization, LayerNormalization, SkipLayerNormalization, SimplifiedLayerNormalization,
//       SkipSimplifiedLayerNormalization, InstanceNormalization, GroupNormalization, GroupNorm,
//       SkipGroupNorm, LpNormalization

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { emitConstant, emitUnsupported, hasInput, hasOutput, staticShape } from './attention_helper.js';

const DEFAULT_EPSILON = 1e-5;
// com.microsoft Skip[Simplified]LayerNormalization schema default
const DEFAULT_SKIP_EPSILON = 1e-12;

function epsilonOption(epsilon: number): string[] {
  return epsilon !== DEFAULT_EPSILON ? [`epsilon: ${epsilon}`] : [];
}

function floatType(emitter: CodeEmitter, tensorName: string): string | null {
  const dataType = emitter.tensorDataType(tensorName) ?? 'float32';
  return dataType === 'float32' || dataType === 'float16' ? dataType : null;
}

// BatchNormalization → batchNormalization
function emitBatchNormalization(node: NodeIR, emitter: CodeEmitter): void {
  if (node.inputs.length !== 5) return emitUnsupported(node, emitter, 'requires five inputs');
  if (Number(node.attributes.training_mode ?? 0)) {
    return emitUnsupported(node, emitter, 'training_mode is not supported');
  }
  const input = emitter.ref(node.inputs[0]);
  const scale = emitter.ref(node.inputs[1]);
  const bias = emitter.ref(node.inputs[2]);
  const mean = emitter.ref(node.inputs[3]);
  const variance = emitter.ref(node.inputs[4]);
  const output = emitter.declare(node.outputs[0]);

  const epsilon = Number(node.attributes.epsilon ?? DEFAULT_EPSILON);
  const opts = [`scale: ${scale}`, `bias: ${bias}`, ...epsilonOption(epsilon)];
  emitter.line(`const ${output} = builder.batchNormalization(${input}, ${mean}, ${variance}, { ${opts.join(', ')} });`);
}

// LayerNormalization, SkipLayerNormalization, SimplifiedLayerNormalization, SkipSimplifiedLayerNormalization
function emitLayerNorm(node: NodeIR, emitter: CodeEmitter): void {
  const opType = node.opType;
  if (node.inputs.length < 2) return emitUnsupported(node, emitter, 'requires at least two inputs');

  const isSkip = opType === 'SkipLayerNormalization' || opType === 'SkipSimplifiedLayerNormalization';
  const isSimplified = opType === 'SimplifiedLayerNormalization' || opType === 'SkipSimplifiedLayerNormalization'
    || opType === 'RMSNormalization';
  if (isSkip && (hasOutput(node, 1) || hasOutput(node, 2))) {
    return emitUnsupported(node, emitter, 'mean and inv_std_var outputs are not supported');
  }
  if (!isSkip && node.outputs.filter((o) => o !== '').length > 1) {
    return emitUnsupported(node, emitter, 'output count must be one');
  }

  const dataType = floatType(emitter, node.inputs[0]);
  if (!dataType) return emitUnsupported(node, emitter, 'unsupported data type');
  const inputShape = emitter.tensorShape(node.inputs[0]);
  if (!inputShape) return emitUnsupported(node, emitter, 'input shape is unknown');
  const rank = inputShape.length;

  let axis = Number(node.attributes.axis ?? -1);
  if (axis < 0) axis += rank;
  const axes = Array.from({ length: rank - axis }, (_, i) => axis + i);

  const scaleIdx = isSkip ? 2 : 1;
  const biasIdx = isSkip ? 3 : 2;
  if (!hasInput(node, scaleIdx)) return emitUnsupported(node, emitter, 'scale input is required');
  const scale = emitter.ref(node.inputs[scaleIdx]);
  const bias = hasInput(node, biasIdx) ? emitter.ref(node.inputs[biasIdx]) : undefined;
  const epsilon = Number(node.attributes.epsilon ?? (isSkip ? DEFAULT_SKIP_EPSILON : DEFAULT_EPSILON));

  const output = emitter.declare(node.outputs[0]);
  let input = emitter.ref(node.inputs[0]);

  if (isSkip) {
    const skipSum = `${output}_add_skip`;
    emitter.line(`const ${skipSum} = builder.add(${input}, ${emitter.ref(node.inputs[1])});`);
    input = skipSum;
    // SkipLayerNormalization: pre-norm bias is input 4; SkipSimplified: bias (input 3) is folded into the sum.
    const residualBias = opType === 'SkipLayerNormalization'
      ? (hasInput(node, 4) ? emitter.ref(node.inputs[4]) : undefined)
      : bias;
    if (residualBias !== undefined) {
      const biased = `${output}_add_bias`;
      emitter.line(`const ${biased} = builder.add(${input}, ${residualBias});`);
      input = biased;
    }
    if (hasOutput(node, 3)) emitter.line(`const ${emitter.declare(node.outputs[3])} = ${input};`);
  }

  if (!isSimplified) {
    const opts = [`axes: [${axes.join(', ')}]`, `scale: ${scale}`];
    if (bias !== undefined) opts.push(`bias: ${bias}`);
    opts.push(...epsilonOption(epsilon));
    emitter.line(`const ${output} = builder.layerNormalization(${input}, { ${opts.join(', ')} });`);
    return;
  }

  // WebNN has no RMS norm: X / sqrt(reduceMean(X^2) + eps) * scale [+ bias]
  const two = `${output}_two`;
  const eps = `${output}_eps`;
  emitConstant(emitter, two, dataType, [], [2]);
  emitConstant(emitter, eps, dataType, [], [epsilon]);
  emitter.line(`const ${output}_pow = builder.pow(${input}, ${two});`);
  emitter.line(`const ${output}_mean = builder.reduceMean(${output}_pow, { axes: [${axes.join(', ')}], keepDimensions: true });`);
  emitter.line(`const ${output}_add = builder.add(${output}_mean, ${eps});`);
  emitter.line(`const ${output}_sqrt = builder.sqrt(${output}_add);`);
  emitter.line(`const ${output}_div = builder.div(${input}, ${output}_sqrt);`);
  if (bias !== undefined && opType === 'SimplifiedLayerNormalization') {
    emitter.line(`const ${output}_mul = builder.mul(${scale}, ${output}_div);`);
    emitter.line(`const ${output} = builder.add(${output}_mul, ${bias});`);
  } else {
    emitter.line(`const ${output} = builder.mul(${scale}, ${output}_div);`);
  }
}

// InstanceNormalization → instanceNormalization (4D only; other ranks are reshaped)
function emitInstanceNormalization(node: NodeIR, emitter: CodeEmitter): void {
  const inputShape = staticShape(emitter, node.inputs[0]);
  if (inputShape && inputShape.length < 3) return emitUnsupported(node, emitter, 'input must have rank >= 3');
  // Without a known shape the input is assumed to be 4D (the common case).
  const rank = inputShape ? inputShape.length : 4;

  let input = emitter.ref(node.inputs[0]);
  const scale = emitter.ref(node.inputs[1]);
  const bias = emitter.ref(node.inputs[2]);
  const output = emitter.declare(node.outputs[0]);
  const epsilon = Number(node.attributes.epsilon ?? DEFAULT_EPSILON);

  if (rank !== 4) {
    // Pad with trailing 1s (rank 3) or fold the extra dims into dim 3.
    const newShape = rank < 4
      ? [...inputShape!, ...new Array(4 - rank).fill(1)]
      : [...inputShape!.slice(0, 3), inputShape!.slice(3).reduce((a, b) => a * b, 1)];
    const reshaped = `${output}_reshape_input`;
    emitter.line(`const ${reshaped} = builder.reshape(${input}, [${newShape.join(', ')}]);`);
    input = reshaped;
  }

  const opts = [`scale: ${scale}`, `bias: ${bias}`, ...epsilonOption(epsilon)];
  if (rank === 4) {
    emitter.line(`const ${output} = builder.instanceNormalization(${input}, { ${opts.join(', ')} });`);
  } else {
    emitter.line(`const ${output}_norm = builder.instanceNormalization(${input}, { ${opts.join(', ')} });`);
    emitter.line(`const ${output} = builder.reshape(${output}_norm, [${inputShape!.join(', ')}]);`);
  }
}

// GroupNormalization (ai.onnx), GroupNorm / SkipGroupNorm (com.microsoft):
// reshape{N,G,(C/G)*spatial,1} → instanceNormalization → reshape → mul(gamma) → add(beta)
function emitGroupNorm(node: NodeIR, emitter: CodeEmitter): void {
  const opType = node.opType;
  const isContrib = opType === 'GroupNorm' || opType === 'SkipGroupNorm';
  const isSkip = opType === 'SkipGroupNorm';

  if (node.inputs.length < 3) return emitUnsupported(node, emitter, 'requires X, scale and bias inputs');
  if (isSkip && !hasInput(node, 3)) return emitUnsupported(node, emitter, 'requires the skip input');

  const shape = staticShape(emitter, node.inputs[0]);
  if (!shape || shape.length < 3) return emitUnsupported(node, emitter, 'input must have a static rank >= 3 shape');
  const rank = shape.length;

  const epsilon = Number(node.attributes.epsilon ?? DEFAULT_EPSILON);
  const channelsLast = isContrib && Number(node.attributes.channels_last ?? 1) !== 0;
  const groups = Number(node.attributes[isContrib ? 'groups' : 'num_groups'] ?? 0);
  const channelAxis = channelsLast ? rank - 1 : 1;
  const batch = shape[0];
  const channels = shape[channelAxis];
  if (groups <= 0 || channels % groups !== 0) {
    return emitUnsupported(node, emitter, 'requires groups > 0 and channels divisible by groups');
  }

  const activation = Number(node.attributes.activation ?? 0);
  if (isContrib && activation !== 0 && activation !== 1) {
    return emitUnsupported(node, emitter, 'only activation 0 (None) or 1 (SiLU) is supported');
  }
  if (!isContrib && Number(node.attributes.stash_type ?? 1) !== 1) {
    return emitUnsupported(node, emitter, 'only stash_type 1 (FLOAT) is supported');
  }

  const gammaShape = staticShape(emitter, node.inputs[1]);
  const betaShape = staticShape(emitter, node.inputs[2]);
  for (const p of [gammaShape, betaShape]) {
    if (!p || p.length !== 1 || (p[0] !== channels && p[0] !== groups)) {
      return emitUnsupported(node, emitter, 'scale/bias must be 1D of size channels or groups');
    }
  }
  let skipShape: number[] | null = null;
  let residualBiasPresent = false;
  if (isSkip) {
    skipShape = staticShape(emitter, node.inputs[3]);
    if (!skipShape || (skipShape.length !== 2 && skipShape.length !== rank)) {
      return emitUnsupported(node, emitter, 'skip must be 2D or match the input rank');
    }
    residualBiasPresent = hasInput(node, 4);
    if (hasOutput(node, 2)) return emitUnsupported(node, emitter, 'output count must not exceed 2');
  }

  let spatialCount = 1;
  for (let i = 1; i < rank; i++) if (i !== channelAxis) spatialCount *= shape[i];
  const mergedCount = (channels / groups) * spatialCount;
  const nchwShape = [batch, channels, ...shape.slice(1).filter((_, i) => i + 1 !== channelAxis)];
  const channelBroadcastShape = new Array(rank).fill(1);
  channelBroadcastShape[1] = channels;

  const output = emitter.declare(node.outputs[0]);
  const v = (suffix: string) => `${output}_${suffix}`;
  let input = emitter.ref(node.inputs[0]);

  if (isSkip) {
    let skip = emitter.ref(node.inputs[3]);
    if (skipShape!.length === 2) {
      const skipBroadcast = new Array(rank).fill(1);
      skipBroadcast[0] = batch;
      skipBroadcast[channelAxis] = channels;
      emitter.line(`const ${v('skip_r')} = builder.reshape(${skip}, [${skipBroadcast.join(', ')}]);`);
      skip = v('skip_r');
    }
    emitter.line(`const ${v('add_skip')} = builder.add(${input}, ${skip});`);
    input = v('add_skip');

    if (residualBiasPresent) {
      let residualBias = emitter.ref(node.inputs[4]);
      if (!channelsLast) {
        emitter.line(`const ${v('residual_bias_r')} = builder.reshape(${residualBias}, [${channelBroadcastShape.join(', ')}]);`);
        residualBias = v('residual_bias_r');
      }
      emitter.line(`const ${v('add_residual_bias')} = builder.add(${input}, ${residualBias});`);
      input = v('add_residual_bias');
    }
    if (hasOutput(node, 1)) emitter.line(`const ${emitter.declare(node.outputs[1])} = ${input};`);
  }

  if (channelsLast) {
    const toNchw = [0, rank - 1, ...Array.from({ length: rank - 2 }, (_, i) => i + 1)];
    emitter.line(`const ${v('to_nchw')} = builder.transpose(${input}, { permutation: [${toNchw.join(', ')}] });`);
    input = v('to_nchw');
  }

  emitter.line(`const ${v('grouped')} = builder.reshape(${input}, [${batch}, ${groups}, ${mergedCount}, 1]);`);
  // No scale/bias here so a backend can match the plain mean-variance-normalization subgraph.
  emitter.line(`const ${v('normalized')} = builder.instanceNormalization(${v('grouped')}, { epsilon: ${epsilon} });`);
  emitter.line(`const ${v('restored')} = builder.reshape(${v('normalized')}, [${nchwShape.join(', ')}]);`);

  // Per-channel (C) or per-group (G) parameters → [1, C, 1, ..., 1]
  const toChannelBroadcast = (tensorName: string, paramShape: number[], tag: string): string => {
    const param = emitter.ref(tensorName);
    const out = v(`${tag}_bc`);
    if (paramShape[0] === channels) {
      emitter.line(`const ${out} = builder.reshape(${param}, [${channelBroadcastShape.join(', ')}]);`);
      return out;
    }
    emitter.line(`const ${v(`${tag}_g`)} = builder.reshape(${param}, [${groups}, 1]);`);
    emitter.line(`const ${v(`${tag}_gx`)} = builder.expand(${v(`${tag}_g`)}, [${groups}, ${channels / groups}]);`);
    emitter.line(`const ${out} = builder.reshape(${v(`${tag}_gx`)}, [${channelBroadcastShape.join(', ')}]);`);
    return out;
  };
  const gamma = toChannelBroadcast(node.inputs[1], gammaShape!, 'gamma');
  emitter.line(`const ${v('scaled')} = builder.mul(${v('restored')}, ${gamma});`);
  const beta = toChannelBroadcast(node.inputs[2], betaShape!, 'beta');
  let result = v('affine');
  emitter.line(`const ${result} = builder.add(${v('scaled')}, ${beta});`);

  if (isContrib && activation === 1) {
    emitter.line(`const ${v('sigmoid')} = builder.sigmoid(${result});`);
    emitter.line(`const ${v('silu')} = builder.mul(${result}, ${v('sigmoid')});`);
    result = v('silu');
  }

  if (channelsLast) {
    const toNhwc = [0, ...Array.from({ length: rank - 2 }, (_, i) => i + 2), 1];
    emitter.line(`const ${output} = builder.transpose(${result}, { permutation: [${toNhwc.join(', ')}] });`);
  } else {
    emitter.line(`const ${output} = ${result};`);
  }
}

// LpNormalization: x / max(reduceL{1,2}(x, axis), tiny)
function emitLpNormalization(node: NodeIR, emitter: CodeEmitter): void {
  const dataType = floatType(emitter, node.inputs[0]);
  if (!dataType) return emitUnsupported(node, emitter, 'unsupported data type');
  const inputShape = emitter.tensorShape(node.inputs[0]);
  if (!inputShape) return emitUnsupported(node, emitter, 'input shape is unknown');

  const p = Number(node.attributes.p ?? 2);
  let axis = Number(node.attributes.axis ?? -1);
  if (axis < 0) axis += inputShape.length;

  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const eps = `${output}_eps`;
  // Smallest positive normal value of the data type
  emitConstant(emitter, eps, dataType, [], [dataType === 'float16' ? 6.103515625e-5 : 1.1754943508222875e-38]);
  emitter.line(`const ${output}_norm = builder.${p === 1 ? 'reduceL1' : 'reduceL2'}(${input}, { axes: [${axis}], keepDimensions: true });`);
  emitter.line(`const ${output}_denom = builder.max(${output}_norm, ${eps});`);
  emitter.line(`const ${output} = builder.div(${input}, ${output}_denom);`);
}

registerOnnxOp('BatchNormalization', emitBatchNormalization);
registerOnnxOp('LayerNormalization', emitLayerNorm);
registerOnnxOp('SkipLayerNormalization', emitLayerNorm);
registerOnnxOp('SimplifiedLayerNormalization', emitLayerNorm);
registerOnnxOp('RMSNormalization', emitLayerNorm);
registerOnnxOp('SkipSimplifiedLayerNormalization', emitLayerNorm);
registerOnnxOp('InstanceNormalization', emitInstanceNormalization);
registerOnnxOp('GroupNormalization', emitGroupNorm);
registerOnnxOp('GroupNorm', emitGroupNorm);
registerOnnxOp('SkipGroupNorm', emitGroupNorm);
registerOnnxOp('LpNormalization', emitLpNormalization);
