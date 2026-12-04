// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/
// Miscellaneous ops: Resize, GatherElements, GatherND, ScatterElements, ScatterND,
// ArgMax, ArgMin, CumSum, DepthToSpace, SpaceToDepth, Trilu, Min, Max, Mean,
// Equal, Greater, GreaterOrEqual, Less, LessOrEqual, Not, LogicalAnd, LogicalOr, Xor

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp, registerOnnxOps } from '../registry.js';
import { emitConstant, emitUnsupported, staticShape } from './attention_helper.js';

// resize_op_builder.cc
// Axes resample2d operates on, inferred from the (up to 2) dims that change; supports NCHW and NHWC.
function resample2dAxes(changed: number[]): number[] | null {
  if (changed.length > 2) return null;
  if (changed.length === 2) return changed;
  if (changed.length === 1) return changed[0] < 3 ? [changed[0], changed[0] + 1] : [changed[0] - 1, changed[0]];
  return [2, 3];
}

function emitResize(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);

  const inputShapeAny = emitter.tensorShape(node.inputs[0]);
  if (inputShapeAny && inputShapeAny.length !== 4) {
    return emitUnsupported(node, emitter, `only 4D input is supported, got ${inputShapeAny.length}D`);
  }
  if (Number(node.attributes.antialias ?? 0) !== 0) return emitUnsupported(node, emitter, 'antialias is not supported');
  if (Number(node.attributes.exclude_outside ?? 0) !== 0) return emitUnsupported(node, emitter, 'exclude_outside is not supported');
  const keepAspect = String(node.attributes.keep_aspect_ratio_policy ?? 'stretch');
  if (keepAspect !== 'stretch') return emitUnsupported(node, emitter, `keep_aspect_ratio_policy '${keepAspect}' is not supported`);
  if (String(node.attributes.mode ?? 'nearest') !== 'nearest' && String(node.attributes.mode ?? 'nearest') !== 'linear') {
    return emitUnsupported(node, emitter, `mode '${String(node.attributes.mode)}' is not supported`);
  }

  const mode = (node.attributes.mode as string) ?? 'nearest';
  const opts: string[] = [];

  if (mode === 'linear') {
    opts.push(`mode: 'linear'`);
  } else {
    opts.push(`mode: 'nearest-neighbor'`);
  }

  // Helper: check if input is an empty placeholder tensor (shape [0])
  const isEmpty = (idx: number) =>
    node.inputs.length <= idx || node.inputs[idx] === '' ||
    (emitter.isConstant(node.inputs[idx]) && emitter.constantShape(node.inputs[idx]).some(d => d === 0));

  const hasScales = !isEmpty(2);
  const hasSizes = !isEmpty(3);

  // Resolve axes — opset 18+ may specify axes attribute
  const axesAttr = node.attributes.axes as number[] | undefined;

  if (hasSizes) {
    // ORT reads sizes from constant initializer and extracts spatial dims only.
    // WebNN resample2d expects sizes as a JS array of [height, width].
    if (emitter.isConstant(node.inputs[3])) {
      const sizesValues = emitter.constantIntValues(node.inputs[3]);
      if (sizesValues) {
        if (axesAttr && axesAttr.length === 2) {
          // Opset 18+: sizes already contains 2 spatial values
          opts.push(`sizes: [${sizesValues.join(', ')}]`);
          opts.push(`axes: [${axesAttr.join(', ')}]`);
        } else if (sizesValues.length === 4) {
          // Opset 11-17: sizes has 4 elements; resample the (at most 2) dims that change
          const inShape = staticShape(emitter, node.inputs[0]);
          const changed = sizesValues.map((s, i) => (inShape && inShape[i] === s ? -1 : i)).filter((i) => i >= 0);
          const axes = resample2dAxes(changed);
          if (!axes) return emitUnsupported(node, emitter, 'resample2d can resize at most 2 axes');
          opts.push(`sizes: [${sizesValues[axes[0]]}, ${sizesValues[axes[1]]}]`);
          opts.push(`axes: [${axes.join(', ')}]`);
        } else {
          opts.push(`sizes: [${sizesValues.join(', ')}]`);
        }
      } else {
        opts.push(`sizes: ${emitter.ref(node.inputs[3])}`);
      }
    } else {
      // Sizes is computed dynamically (e.g., from Shape → Slice → Concat chain).
      // Try to trace through a Concat node to find the constant spatial dims.
      let resolved = false;
      const producer = emitter.findProducerNode(node.inputs[3]);
      if (producer && producer.opType === 'Concat') {
        // Common pattern: Concat([shape[:2], [target_h, target_w]])
        // The last input to Concat is typically the constant spatial dims
        for (let i = producer.inputs.length - 1; i >= 0; i--) {
          if (emitter.isConstant(producer.inputs[i])) {
            const spatialValues = emitter.constantIntValues(producer.inputs[i]);
            if (spatialValues && spatialValues.length === 2) {
              opts.push(`sizes: [${spatialValues.join(', ')}]`);
              opts.push(`axes: [2, 3]`);
              resolved = true;
              break;
            }
          }
        }
      }
      if (!resolved) {
        // Fallback: try output shape
        const outputShape = emitter.tensorShape(node.outputs[0]);
        if (outputShape && outputShape.length === 4 &&
            typeof outputShape[2] === 'number' && typeof outputShape[3] === 'number') {
          opts.push(`sizes: [${outputShape[2]}, ${outputShape[3]}]`);
          opts.push(`axes: [2, 3]`);
        } else {
          emitter.comment(`WARNING: Resize sizes is dynamic and could not be resolved`);
          opts.push(`sizes: ${emitter.ref(node.inputs[3])}`);
        }
      }
    }
  } else if (hasScales) {
    if (emitter.isConstant(node.inputs[2])) {
      const scalesRaw = emitter.constantRawData(node.inputs[2]);
      if (scalesRaw && scalesRaw.byteLength > 0) {
        const aligned = new ArrayBuffer(scalesRaw.byteLength);
        new Uint8Array(aligned).set(scalesRaw);
        const scalesValues = Array.from(new Float32Array(aligned));
        if (axesAttr && axesAttr.length === 2) {
          opts.push(`scales: [${scalesValues.join(', ')}]`);
          opts.push(`axes: [${axesAttr.join(', ')}]`);
        } else if (scalesValues.length === 4) {
          const changed = scalesValues.map((s, i) => (s === 1 ? -1 : i)).filter((i) => i >= 0);
          const axes = resample2dAxes(changed);
          if (!axes) return emitUnsupported(node, emitter, 'resample2d can resize at most 2 axes');
          opts.push(`scales: [${scalesValues[axes[0]]}, ${scalesValues[axes[1]]}]`);
          opts.push(`axes: [${axes.join(', ')}]`);
        } else {
          opts.push(`scales: [${scalesValues.join(', ')}]`);
        }
      } else {
        opts.push(`scales: ${emitter.ref(node.inputs[2])}`);
      }
    } else {
      opts.push(`scales: ${emitter.ref(node.inputs[2])}`);
    }
  }

  // coordinate_transformation_mode is ignored like ORT: resample2d has no such option (half-pixel only).
  emitter.line(`const ${output} = builder.resample2d(${input}, { ${opts.join(', ')} });`);
}

// gather_elements_op_builder.cc
function emitGatherElements(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const indices = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);
  const axis = (node.attributes.axis as number) ?? 0;
  emitter.line(`const ${output} = builder.gatherElements(${input}, ${indices}, { axis: ${axis} });`);
}

// gathernd_op_builder.cc
function emitGatherND(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const indices = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);
  emitter.line(`const ${output} = builder.gatherND(${input}, ${indices});`);
}

// scatter_elements_op_builder.cc
function emitScatterElements(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const indices = emitter.ref(node.inputs[1]);
  const updates = emitter.ref(node.inputs[2]);
  const output = emitter.declare(node.outputs[0]);
  const axis = (node.attributes.axis as number) ?? 0;
  emitter.line(`const ${output} = builder.scatterElements(${input}, fitIndices('scatterElements', ${indices}), ${updates}, { axis: ${axis} });`);
}

// scatternd_op_builder.cc
function emitScatterND(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const indices = emitter.ref(node.inputs[1]);
  const updates = emitter.ref(node.inputs[2]);
  const output = emitter.declare(node.outputs[0]);
  emitter.line(`const ${output} = builder.scatterND(${input}, fitIndices('scatterND', ${indices}), ${updates});`);
}

// argmax_min_op_builder.cc
function emitArgMaxMin(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const webnnOp = node.opType === 'ArgMax' ? 'argMax' : 'argMin';
  let axis = (node.attributes.axis as number) ?? 0;
  const keepdims = (node.attributes.keepdims as number) ?? 1;

  // WebNN axis is unsigned long — normalize negative values
  if (axis < 0) {
    const inputShape = emitter.tensorShape(node.inputs[0]);
    if (inputShape) axis += inputShape.length;
  }

  const opts: string[] = [];
  if (!keepdims) opts.push(`keepDimensions: false`);
  // ONNX ArgMax/ArgMin output int64 by default; WebNN defaults to int32.
  // Match the model's declared output type.
  const outputDtype = emitter.tensorDataType(node.outputs[0]);
  if (outputDtype && outputDtype !== 'int32') {
    opts.push(`outputDataType: '${outputDtype}'`);
  }

  const optsStr = opts.length > 0 ? `, { ${opts.join(', ')} }` : '';
  emitter.line(`const ${output} = builder.${webnnOp}(${input}, ${axis}${optsStr});`);
}

// cumsum_op_builder.cc
function emitCumSum(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const axis = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);
  const exclusive = (node.attributes.exclusive as number) ?? 0;
  const reverse = (node.attributes.reverse as number) ?? 0;

  const opts: string[] = [];
  if (exclusive) opts.push(`exclusive: true`);
  if (reverse) opts.push(`reversed: true`);

  const optsStr = opts.length > 0 ? `, { ${opts.join(', ')} }` : '';
  emitter.line(`const ${output} = builder.cumulativeSum(${input}, ${axis}${optsStr});`);
}

// depthToSpace_op_builder.cc — DepthToSpace
// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/depthToSpace_op_builder.cc
// WebNN does not have depthToSpace; ORT decomposes it into reshape → transpose → reshape.
function emitDepthToSpace(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const blocksize = (node.attributes.blocksize as number) ?? 1;
  const mode = (node.attributes.mode as string) ?? 'DCR';

  // Requires known input shape [batch, channels, height, width]
  const inputShape = emitter.tensorShape(node.inputs[0]);
  if (!inputShape || inputShape.length !== 4) {
    emitter.comment(`DepthToSpace: unknown input shape, cannot decompose`);
    return;
  }
  const [batch, channels, height, width] = inputShape;
  const newC = `${Number(channels) / (blocksize * blocksize)}`;
  const newH = `${Number(height) * blocksize}`;
  const newW = `${Number(width) * blocksize}`;

  let shape1: string;
  let perm: string;
  if (mode === 'CRD') {
    shape1 = `[${batch}, ${newC}, ${blocksize}, ${blocksize}, ${height}, ${width}]`;
    perm = `[0, 1, 4, 2, 5, 3]`;
  } else {
    // DCR (default)
    shape1 = `[${batch}, ${blocksize}, ${blocksize}, ${newC}, ${height}, ${width}]`;
    perm = `[0, 3, 4, 1, 5, 2]`;
  }
  const shape2 = `[${batch}, ${newC}, ${newH}, ${newW}]`;

  // Step 1: Reshape to 6D
  emitter.line(`const ${output}_r1 = builder.reshape(${input}, ${shape1});`);
  // Step 2: Transpose
  emitter.line(`const ${output}_t = builder.transpose(${output}_r1, { permutation: ${perm} });`);
  // Step 3: Reshape to output shape
  emitter.line(`const ${output} = builder.reshape(${output}_t, ${shape2});`);
}

// SpaceToDepth — inverse of DepthToSpace, decomposed into reshape → transpose → reshape.
function emitSpaceToDepth(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const blocksize = (node.attributes.blocksize as number) ?? 1;

  const inputShape = emitter.tensorShape(node.inputs[0]);
  if (!inputShape || inputShape.length !== 4) {
    emitter.comment(`SpaceToDepth: unknown input shape, cannot decompose`);
    return;
  }
  const [batch, channels, height, width] = inputShape;
  const newC = `${Number(channels) * blocksize * blocksize}`;
  const newH = `${Number(height) / blocksize}`;
  const newW = `${Number(width) / blocksize}`;

  // Reshape [b, c, h, w] → [b, c, h/bs, bs, w/bs, bs]
  const shape1 = `[${batch}, ${channels}, ${newH}, ${blocksize}, ${newW}, ${blocksize}]`;
  // Transpose → [b, bs, bs, c, h/bs, w/bs] (ONNX SpaceToDepth output channel order is block-major)
  const perm = `[0, 3, 5, 1, 2, 4]`;
  // Reshape → [b, c*bs*bs, h/bs, w/bs]
  const shape2 = `[${batch}, ${newC}, ${newH}, ${newW}]`;

  emitter.line(`const ${output}_r1 = builder.reshape(${input}, ${shape1});`);
  emitter.line(`const ${output}_t = builder.transpose(${output}_r1, { permutation: ${perm} });`);
  emitter.line(`const ${output} = builder.reshape(${output}_t, ${shape2});`);
}

// triangular_op_builder.cc
function emitTrilu(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const upper = (node.attributes.upper as number) ?? 1;
  const webnnOp = upper ? 'triangular' : 'triangular';
  const opts: string[] = [];
  if (!upper) opts.push(`upper: false`);
  // ONNX Trilu input[1] is a scalar tensor for k; WebNN expects a plain integer
  if (node.inputs.length > 1 && node.inputs[1] !== '') {
    const kVals = emitter.constantIntValues(node.inputs[1]);
    if (kVals && kVals.length === 1) {
      opts.push(`diagonal: ${kVals[0]}`);
    } else {
      // Fallback: should not happen (k is always a constant scalar in practice)
      opts.push(`diagonal: ${emitter.ref(node.inputs[1])}`);
    }
  }
  const optsStr = opts.length > 0 ? `, { ${opts.join(', ')} }` : '';
  emitter.line(`const ${output} = builder.${webnnOp}(${input}${optsStr});`);
}

// logical_op_builder.cc
function emitLogicalBinary(node: NodeIR, emitter: CodeEmitter): void {
  const a = emitter.ref(node.inputs[0]);
  const b = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);

  const opMap: Record<string, string> = {
    Equal: 'equal',
    Greater: 'greater',
    GreaterOrEqual: 'greaterOrEqual',
    Less: 'lesser',
    LessOrEqual: 'lesserOrEqual',
  };
  const webnnOp = opMap[node.opType] ?? 'equal';
  emitter.line(`const ${output} = builder.${webnnOp}(${a}, ${b});`);
}

function emitLogicalNot(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  emitter.line(`const ${output} = builder.logicalNot(${input});`);
}

// min/max/mean → element-wise reduction via chain
function emitMinMaxMean(node: NodeIR, emitter: CodeEmitter): void {
  const output = emitter.declare(node.outputs[0]);
  const webnnOp = node.opType === 'Min' ? 'min' : node.opType === 'Max' ? 'max' : 'add';

  if (node.inputs.length === 2) {
    const a = emitter.ref(node.inputs[0]);
    const b = emitter.ref(node.inputs[1]);
    if (node.opType === 'Mean') {
      const sum = emitter.declare(`${node.outputs[0]}_sum`);
      emitter.line(`const ${sum} = builder.add(${a}, ${b});`);
      emitter.line(`const ${output} = builder.div(${sum}, builder.constant({ dataType: 'float32', shape: [] }, new Float32Array([${node.inputs.length}])));`);
    } else {
      emitter.line(`const ${output} = builder.${webnnOp}(${a}, ${b});`);
    }
  } else {
    // Chain multiple inputs
    let result = emitter.ref(node.inputs[0]);
    for (let i = 1; i < node.inputs.length; i++) {
      const next = emitter.ref(node.inputs[i]);
      const tmp = emitter.declare(`${node.outputs[0]}_chain_${i}`);
      emitter.line(`const ${tmp} = builder.${webnnOp}(${result}, ${next});`);
      result = tmp;
    }
    if (node.opType === 'Mean') {
      emitter.line(`const ${output} = builder.div(${result}, builder.constant({ dataType: 'float32', shape: [] }, new Float32Array([${node.inputs.length}])));`);
    } else {
      emitter.line(`const ${output} = ${result};`);
    }
  }
}

// qdq_op_builder.cc — DequantizeLinear, QuantizeLinear
// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/qdq_op_builder.cc
// WebNN signature: builder.dequantizeLinear(input, scale, zeroPoint, options?)
//                  builder.quantizeLinear(input, scale, zeroPoint, options?)

// WebNN dequantizeLinear only supports [int8, uint8, int4, uint4] as input types.
const WEBNN_DQL_SUPPORTED_TYPES = new Set(['int8', 'uint8', 'int4', 'uint4']);

function emitQDQ(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const scale = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);
  const hasZeroPoint = node.inputs.length > 2 && node.inputs[2] !== '';
  const webnnOp = node.opType === 'DequantizeLinear' ? 'dequantizeLinear' : 'quantizeLinear';

  // DEVIATION: WebNN dequantizeLinear does not support int32 (or float16/float32) inputs,
  // but ONNX DequantizeLinear does (e.g. output of MatMulInteger/ConvInteger).
  // Decompose manually: output = (cast(input, float32) - cast(zeroPoint, float32)) * scale
  const inputDtype = emitter.tensorDataType(node.inputs[0]);
  if (node.opType === 'DequantizeLinear' && inputDtype && !WEBNN_DQL_SUPPORTED_TYPES.has(inputDtype)) {
    emitter.comment(`DequantizeLinear decomposed: input type '${inputDtype}' not supported by WebNN dequantizeLinear`);
    const castInput = `${output}_cast_input`;
    emitter.line(`const ${castInput} = builder.cast(${input}, 'float32');`);
    if (hasZeroPoint) {
      const castZp = `${output}_cast_zp`;
      emitter.line(`const ${castZp} = builder.cast(${emitter.ref(node.inputs[2])}, 'float32');`);
      emitter.line(`const ${output} = builder.mul(builder.sub(${castInput}, ${castZp}), ${scale});`);
    } else {
      emitter.line(`const ${output} = builder.mul(${castInput}, ${scale});`);
    }
    return;
  }

  const blockSize = (node.attributes.block_size as number) ?? 0;
  let axis = (node.attributes.axis as number) ?? 1;

  // Get input shape to determine rank for reshaping.
  // QDQ ops preserve shape, so fall back to output shape if input shape is unknown.
  const inputShape = emitter.tensorShape(node.inputs[0]) ?? emitter.tensorShape(node.outputs[0]);
  const inputRank = inputShape ? inputShape.length : 0;
  if (axis < 0 && inputRank > 0) {
    axis = axis + inputRank;
  }

  // ORT qdq_op_builder.cc: WebNN requires scale and zeroPoint to have the same rank as input.
  // For per-tensor quantization (scalar scale), reshape to [1,1,...,1].
  // For per-axis quantization (1D scale), reshape to [1,...,N,...,1] with N at the axis position.
  let scaleRef = scale;
  let zpRef: string | undefined;
  let zpShape: string | undefined; // track shape for synthesized zeroPoint

  const scaleShape = emitter.isConstant(node.inputs[1]) ? emitter.constantShape(node.inputs[1]) : null;
  const scaleShapeFromGraph = emitter.tensorShape(node.inputs[1]);
  const effectiveScaleRank = scaleShape ? scaleShape.length : (scaleShapeFromGraph ? scaleShapeFromGraph.length : -1);

  if (effectiveScaleRank === 0 && inputRank > 0) {
    // Scalar scale — reshape to all-ones shape matching input rank.
    const targetShape = Array(inputRank).fill(1);
    scaleRef = `${output}_scale_reshaped`;
    emitter.line(`const ${scaleRef} = builder.reshape(${scale}, [${targetShape.join(', ')}]);`);
    zpShape = `[${targetShape.join(', ')}]`;

    if (hasZeroPoint) {
      zpRef = `${output}_zp_reshaped`;
      emitter.line(`const ${zpRef} = builder.reshape(${emitter.ref(node.inputs[2])}, [${targetShape.join(', ')}]);`);
    }
  } else if (effectiveScaleRank === 1 && inputRank > 1 &&
             blockSize === 0) {
    // Per-axis quantization: reshape scale to [1,...,scaleSize,...,1] to match input rank.
    // WebNN requires scale rank == input rank (Chromium validates this strictly).
    const scaleSize = scaleShape ? scaleShape[0] : (scaleShapeFromGraph ? scaleShapeFromGraph[0] : null);
    if (scaleSize !== null) {
      const targetShape = Array(inputRank).fill(1);
      targetShape[axis] = scaleSize;
      scaleRef = `${output}_scale_reshaped`;
      emitter.line(`const ${scaleRef} = builder.reshape(${scale}, [${targetShape.join(', ')}]);`);
      zpShape = `[${targetShape.join(', ')}]`;

      if (hasZeroPoint) {
        zpRef = `${output}_zp_reshaped`;
        emitter.line(`const ${zpRef} = builder.reshape(${emitter.ref(node.inputs[2])}, [${targetShape.join(', ')}]);`);
      }
    }
  }

  if (hasZeroPoint && !zpRef) {
    zpRef = emitter.ref(node.inputs[2]);
  }

  if (!hasZeroPoint) {
    // ORT: Create a zero constant with matching type and same shape as (reshaped) scale.
    // DequantizeLinear: zeroPoint type matches input type
    // QuantizeLinear: zeroPoint type matches output type
    const outputDtype = emitter.tensorDataType(node.outputs[0]);
    const zpType = node.opType === 'DequantizeLinear' ? (inputDtype ?? 'uint8') : (outputDtype ?? 'uint8');
    const arrayType = dataTypeToTypedArray(zpType);
    const shape = zpShape ?? (scaleShape ? `[${scaleShape.join(', ')}]` : '[]');
    zpRef = `${output}_zp`;
    emitter.line(`const ${zpRef} = builder.constant({dataType: '${zpType}', shape: ${shape}}, new ${arrayType}([0]));`);
  }

  emitter.line(`const ${output} = builder.${webnnOp}(${input}, ${scaleRef}, ${zpRef});`);
}

function dataTypeToTypedArray(dt: string): string {
  switch (dt) {
    case 'float32': return 'Float32Array';
    case 'float16': return 'Float16Array';
    case 'int8': return 'Int8Array';
    case 'uint8': return 'Uint8Array';
    case 'int32': return 'Int32Array';
    case 'uint32': return 'Uint32Array';
    case 'int64': return 'BigInt64Array';
    case 'uint64': return 'BigUint64Array';
    default: return 'Uint8Array';
  }
}

registerOnnxOp('Resize', emitResize);
registerOnnxOp('GatherElements', emitGatherElements);
registerOnnxOp('GatherND', emitGatherND);
registerOnnxOp('ScatterElements', emitScatterElements);
registerOnnxOp('ScatterND', emitScatterND);
registerOnnxOp('ArgMax', emitArgMaxMin);
registerOnnxOp('ArgMin', emitArgMaxMin);
registerOnnxOp('CumSum', emitCumSum);
registerOnnxOp('DepthToSpace', emitDepthToSpace);
registerOnnxOp('SpaceToDepth', emitSpaceToDepth);
registerOnnxOp('Trilu', emitTrilu);
registerOnnxOps(['Equal', 'Greater', 'GreaterOrEqual', 'Less', 'LessOrEqual'], emitLogicalBinary);
registerOnnxOp('Not', emitLogicalNot);
registerOnnxOps(['Min', 'Max', 'Mean'], emitMinMaxMean);
registerOnnxOps(['DequantizeLinear', 'QuantizeLinear'], emitQDQ);

// logical_op_builder.cc — And, Or, Xor, IsInf, IsNaN
function emitLogicalBinaryBool(node: NodeIR, emitter: CodeEmitter): void {
  const a = emitter.ref(node.inputs[0]);
  const b = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);
  const opMap: Record<string, string> = { And: 'logicalAnd', Or: 'logicalOr', Xor: 'logicalXor' };
  emitter.line(`const ${output} = builder.${opMap[node.opType]}(${a}, ${b});`);
}
registerOnnxOps(['And', 'Or', 'Xor'], emitLogicalBinaryBool);

function emitIsInf(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const detectPositive = (node.attributes.detect_positive as number) ?? 1;
  const detectNegative = (node.attributes.detect_negative as number) ?? 1;
  if (detectPositive && detectNegative) {
    emitter.line(`const ${output} = builder.isInfinite(${input});`);
  } else if (detectPositive) {
    emitter.line(`const ${output}_inf = builder.isInfinite(${input});`);
    emitter.line(`const ${output}_pos = builder.greater(${input}, builder.constant({dataType: 'float32', shape: []}, new Float32Array([0])));`);
    emitter.line(`const ${output} = builder.logicalAnd(${output}_inf, ${output}_pos);`);
  } else if (detectNegative) {
    emitter.line(`const ${output}_inf = builder.isInfinite(${input});`);
    emitter.line(`const ${output}_neg = builder.lesser(${input}, builder.constant({dataType: 'float32', shape: []}, new Float32Array([0])));`);
    emitter.line(`const ${output} = builder.logicalAnd(${output}_inf, ${output}_neg);`);
  } else {
    emitter.line(`const ${output}_inf = builder.isInfinite(${input});`);
    emitter.line(`const ${output} = builder.logicalAnd(${output}_inf, builder.logicalNot(${output}_inf));`);
  }
}
registerOnnxOp('IsInf', emitIsInf);

function emitIsNaN(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  emitter.line(`const ${output} = builder.isNaN(${input});`);
}
registerOnnxOp('IsNaN', emitIsNaN);

// dynamicQuantizeLinear_op_builder.cc
// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/dynamicQuantizeLinear_op_builder.cc
// Decomposes to: reduceMin/Max → scale computation → roundEven(zeroPoint) → cast → quantizeLinear
function emitDynamicQuantizeLinear(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const y = emitter.declare(node.outputs[0]);
  const yScale = node.outputs.length > 1 && node.outputs[1] !== '' ? emitter.declare(node.outputs[1]) : null;
  const yZp = node.outputs.length > 2 && node.outputs[2] !== '' ? emitter.declare(node.outputs[2]) : null;
  emitter.comment('DynamicQuantizeLinear');

  // Q_Min = 0, Q_Max = 255
  const qMin = `${y}_q_min`;
  const qMax = `${y}_q_max`;
  emitter.line(`const ${qMin} = builder.constant({dataType: 'float32', shape: []}, new Float32Array([0]));`);
  emitter.line(`const ${qMax} = builder.constant({dataType: 'float32', shape: []}, new Float32Array([255]));`);

  // ORT reduces to scalars (y_scale / y_zero_point are scalars) and reshapes copies to the input rank for
  // quantizeLinear. DEVIATION: when the input rank is unknown (no value_info), keepDimensions keeps them rank-N instead.
  const inputRank = emitter.tensorShape(node.inputs[0])?.length ?? null;
  const reduceOpts = inputRank === null ? '{ keepDimensions: true }' : '';

  // X_Min = ReduceMin(x), X_Min_Adjusted = Min(X_Min, Q_Min)
  const xMin = `${y}_x_min`;
  emitter.line(`const ${xMin} = builder.reduceMin(${input}${reduceOpts ? ', ' + reduceOpts : ''});`);
  const xMinAdj = `${y}_x_min_adj`;
  emitter.line(`const ${xMinAdj} = builder.min(${xMin}, ${qMin});`);

  // X_Max = ReduceMax(x), X_Max_Adjusted = Max(X_Max, Q_Min)
  const xMax = `${y}_x_max`;
  emitter.line(`const ${xMax} = builder.reduceMax(${input}${reduceOpts ? ', ' + reduceOpts : ''});`);
  const xMaxAdj = `${y}_x_max_adj`;
  emitter.line(`const ${xMaxAdj} = builder.max(${xMax}, ${qMin});`);

  // Scale = (X_Max_Adjusted - X_Min_Adjusted) / 255
  const xRange = `${y}_range`;
  emitter.line(`const ${xRange} = builder.sub(${xMaxAdj}, ${xMinAdj});`);
  const scale = `${y}_scale`;
  emitter.line(`const ${scale} = builder.div(${xRange}, ${qMax});`);

  // Initial_ZeroPoint = Q_Min - X_Min_Adjusted / Scale
  // Clipped = Clamp(Initial_ZeroPoint, 0, 255)
  // Rounded = RoundEven(Clipped)
  // ZeroPoint = Cast(Rounded, 'uint8')
  const minScaled = `${y}_min_scaled`;
  emitter.line(`const ${minScaled} = builder.div(${xMinAdj}, ${scale});`);
  const initZp = `${y}_init_zp`;
  emitter.line(`const ${initZp} = builder.sub(${qMin}, ${minScaled});`);
  const clippedZp = `${y}_clipped_zp`;
  emitter.line(`const ${clippedZp} = builder.clamp(${initZp}, { minValue: 0, maxValue: 255 });`);
  const roundedZp = `${y}_rounded_zp`;
  emitter.line(`const ${roundedZp} = builder.roundEven(${clippedZp});`);
  const zp = `${y}_zp`;
  emitter.line(`const ${zp} = builder.cast(${roundedZp}, 'uint8');`);

  // quantizeLinear needs scale/zeroPoint of the input's rank
  let qScale = scale;
  let qZp = zp;
  if (inputRank !== null && inputRank > 0) {
    const ones = `[${new Array(inputRank).fill(1).join(', ')}]`;
    qScale = `${y}_scale_r`;
    qZp = `${y}_zp_r`;
    emitter.line(`const ${qScale} = builder.reshape(${scale}, ${ones});`);
    emitter.line(`const ${qZp} = builder.reshape(${zp}, ${ones});`);
  }
  emitter.line(`const ${y} = builder.quantizeLinear(${input}, ${qScale}, ${qZp});`);
  // Output the scale and zeroPoint as the DynamicQuantizeLinear outputs
  if (yScale) emitter.line(`const ${yScale} = ${scale};`);
  if (yZp) emitter.line(`const ${yZp} = ${zp};`);
}
registerOnnxOp('DynamicQuantizeLinear', emitDynamicQuantizeLinear);

// lrn_op_builder.cc — Local Response Normalization
// y = x / (bias + alpha * avgPool_over_channels(x^2))^beta, via pow → transpose → pad → averagePool2d → transpose
function emitLRN(node: NodeIR, emitter: CodeEmitter): void {
  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  const inputShape = emitter.tensorShape(node.inputs[0]);
  if (!inputShape || inputShape.length !== 4) return emitUnsupported(node, emitter, 'only 4D input is supported');

  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const alpha = Number(node.attributes.alpha ?? 0.0001);
  const beta = Number(node.attributes.beta ?? 0.75);
  const bias = Number(node.attributes.bias ?? 1.0);
  const size = Number(node.attributes.size ?? 1);
  emitter.comment(`LRN — size=${size}, alpha=${alpha}, beta=${beta}, bias=${bias}`);

  const v = (s: string) => `${output}_${s}`;
  for (const [name, value] of [['alpha', alpha], ['beta', beta], ['bias', bias], ['two', 2]] as const) {
    emitConstant(emitter, v(name), dataType, [], [value]);
  }
  // DEVIATION: ORT computes ceil() on an integer division, so even sizes get trailing = floor((size-1)/2);
  // ONNX pads ceil((size-1)/2) after the channel.
  const leading = Math.floor((size - 1) / 2);
  const trailing = Math.ceil((size - 1) / 2);

  emitter.line(`const ${v('pow1')} = builder.pow(${input}, ${v('two')});`);
  emitter.line(`const ${v('t1')} = builder.transpose(${v('pow1')}, { permutation: [0, 2, 3, 1] });`);
  emitter.line(`const ${v('pad')} = builder.pad(${v('t1')}, [0, 0, 0, ${leading}], [0, 0, 0, ${trailing}]);`);
  emitter.line(`const ${v('pool')} = builder.averagePool2d(${v('pad')}, { windowDimensions: [1, ${size}] });`);
  emitter.line(`const ${v('t2')} = builder.transpose(${v('pool')}, { permutation: [0, 3, 1, 2] });`);
  emitter.line(`const ${v('mul')} = builder.mul(${v('t2')}, ${v('alpha')});`);
  emitter.line(`const ${v('add')} = builder.add(${v('mul')}, ${v('bias')});`);
  emitter.line(`const ${v('pow2')} = builder.pow(${v('add')}, ${v('beta')});`);
  emitter.line(`const ${output} = builder.div(${input}, ${v('pow2')});`);
}
registerOnnxOp('LRN', emitLRN);

// pool_op_builder.cc — GlobalLpPool
function emitGlobalLpPool(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);
  const p = (node.attributes.p as number) ?? 2;
  emitter.comment(`GlobalLpPool (p=${p})`);
  if (p === 2) {
    emitter.line(`const ${output} = builder.l2Pool2d(${input});`);
  } else {
    // General case: (sum(|x|^p))^(1/p)
    const abs = `${output}_abs`;
    const pow = `${output}_pow`;
    emitter.line(`const ${abs} = builder.abs(${input});`);
    const pConst = `${output}_p`;
    emitter.line(`const ${pConst} = builder.constant({dataType: 'float32', shape: []}, new Float32Array([${p}]));`);
    emitter.line(`const ${pow} = builder.pow(${abs}, ${pConst});`);
    const sum = `${output}_sum`;
    emitter.line(`const ${sum} = builder.reduceSum(${pow}, { axes: [2, 3], keepDimensions: true });`);
    const invP = `${output}_invp`;
    emitter.line(`const ${invP} = builder.constant({dataType: 'float32', shape: []}, new Float32Array([${1 / p}]));`);
    emitter.line(`const ${output} = builder.pow(${sum}, ${invP});`);
  }
}
registerOnnxOp('GlobalLpPool', emitGlobalLpPool);
