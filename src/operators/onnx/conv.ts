// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/conv_op_builder.cc
//              and builder_utils.cc (HandleAutoPad, ComputeConvTransposePadsAndOutputShape)
// Maps ONNX Conv, ConvInteger → conv2d, ConvTranspose → convTranspose2d. 1-D convolutions are lowered to 2-D.

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOps } from '../registry.js';
import { emitUnsupported, hasInput, staticShape } from './attention_helper.js';

type AutoPad = 'NOTSET' | 'VALID' | 'SAME_UPPER' | 'SAME_LOWER';

// ComputePad (core/providers/common.h) for one spatial axis
function computeSamePad(inSize: number, stride: number, kernel: number, dilation: number, type: AutoPad): [number, number] {
  const effectiveKernel = (kernel - 1) * dilation + 1;
  const outSize = Math.ceil(inSize / stride);
  const total = Math.max(0, (outSize - 1) * stride + effectiveKernel - inSize);
  return type === 'SAME_UPPER' ? [Math.floor(total / 2), total - Math.floor(total / 2)]
    : [total - Math.floor(total / 2), Math.floor(total / 2)];
}

// ComputeConvTransposePadAndOutputShape for one spatial axis → [padHead, padTail, outSize]
function computeTransposePad(
  inSize: number, stride: number, kernel: number, dilation: number, adj: number,
  type: AutoPad, padHead: number, padTail: number, outSize: number | null,
): [number, number, number] {
  const totalPad = (out: number) => Math.max(0, (inSize - 1) * stride + adj + (kernel - 1) * dilation + 1 - out);
  // SAME_UPPER pads more on the tail; every other mode pads more on the head.
  const distribute = (total: number): [number, number] => (type === 'SAME_UPPER'
    ? [Math.floor(total / 2), total - Math.floor(total / 2)]
    : [total - Math.floor(total / 2), Math.floor(total / 2)]);

  if (outSize !== null) {
    [padHead, padTail] = distribute(totalPad(outSize));
    return [padHead, padTail, outSize];
  }
  if (type === 'SAME_UPPER' || type === 'SAME_LOWER') {
    [padHead, padTail] = distribute(totalPad(inSize * stride));
  }
  return [padHead, padTail, (inSize - 1) * stride + adj + (kernel - 1) * dilation + 1 - padHead - padTail];
}

function emitConv(node: NodeIR, emitter: CodeEmitter): void {
  const isConvInteger = node.opType === 'ConvInteger';
  const isTranspose = node.opType === 'ConvTranspose';
  const webnnOp = isTranspose ? 'convTranspose2d' : 'conv2d';

  // The input shape is often absent from value_info; it is only required for conv1d, SAME auto_pad and ConvTranspose sizes.
  const inputShape = staticShape(emitter, node.inputs[0]);
  const weightShape = staticShape(emitter, node.inputs[1])
    ?? (emitter.isConstant(node.inputs[1]) ? emitter.constantShape(node.inputs[1]) : null);
  if (!weightShape || (weightShape.length !== 3 && weightShape.length !== 4)) {
    return emitUnsupported(node, emitter, 'weight must have a static 3D or 4D shape (only conv 1d / 2d is supported)');
  }
  if (inputShape && inputShape.length !== 3 && inputShape.length !== 4) {
    return emitUnsupported(node, emitter, 'only conv 1d / 2d is supported');
  }
  const is1d = weightShape.length === 3;
  if (is1d && !inputShape) return emitUnsupported(node, emitter, 'conv1d needs a static input shape');
  const outputShape = is1d ? staticShape(emitter, node.outputs[0]) : null;
  if (is1d && !outputShape) return emitUnsupported(node, emitter, 'conv1d needs a static output shape');

  let input = emitter.ref(node.inputs[0]);
  let weight = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);

  const attrArray = (name: string, fallback: number[]) => (node.attributes[name] as number[] | undefined) ?? fallback;
  let strides = attrArray('strides', [1, 1]);
  let dilations = attrArray('dilations', [1, 1]);
  let pads = attrArray('pads', [0, 0, 0, 0]);
  const spatialInput = inputShape ? [...inputShape] : null;
  const spatialWeight = [...weightShape];

  // conv1d: append a trailing 1 dimension to input, weight, strides, dilations and pads
  if (is1d) {
    spatialInput!.push(1);
    spatialWeight.push(1);
    strides = [...strides, 1].slice(0, 2);
    dilations = [...dilations, 1].slice(0, 2);
    if (pads.length === 2) pads = [pads[0], 0, pads[1], 0];
    input = `${output}_x4d`;
    weight = `${output}_w4d`;
    emitter.line(`const ${input} = builder.reshape(${emitter.ref(node.inputs[0])}, [${spatialInput!.join(', ')}]);`);
    emitter.line(`const ${weight} = builder.reshape(${emitter.ref(node.inputs[1])}, [${spatialWeight.join(', ')}]);`);
  }

  const autoPad = String(node.attributes.auto_pad ?? 'NOTSET') as AutoPad;
  const opts: string[] = [];
  const [kH, kW] = [spatialWeight[2], spatialWeight[3]];
  const [inH, inW] = spatialInput ? [spatialInput[2], spatialInput[3]] : [null, null];
  const sameAutoPad = autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER';
  if (inH === null && sameAutoPad) {
    return emitUnsupported(node, emitter, 'auto_pad SAME needs a static input shape');
  }

  if (isTranspose) {
    let outputPadding = attrArray('output_padding', [0, 0]);
    if (outputPadding.length === 1 && is1d) outputPadding = [outputPadding[0], 0];
    let requested = attrArray('output_shape', [-1, -1]);
    if (requested.length === 1 && is1d && requested[0] !== -1) requested = [requested[0], 1];
    if (inH !== null && inW !== null) {
      const [padTop, padBottom, outH] = computeTransposePad(
        inH, strides[0], kH, dilations[0], outputPadding[0], autoPad, pads[0], pads[2],
        requested[0] === -1 ? null : requested[0]);
      const [padLeft, padRight, outW] = computeTransposePad(
        inW, strides[1], kW, dilations[1], outputPadding[1], autoPad, pads[1], pads[3],
        requested[1] === -1 ? null : requested[1]);
      pads = [padTop, padLeft, padBottom, padRight];
      opts.push(`outputPadding: [${outputPadding.join(', ')}]`);
      opts.push(`outputSizes: [${outH}, ${outW}]`);
    } else {
      // Without the input shape the output size cannot be computed; pass the attributes through.
      if (outputPadding.some((p) => p !== 0)) opts.push(`outputPadding: [${outputPadding.join(', ')}]`);
      if (requested[0] !== -1 && requested[1] !== -1) opts.push(`outputSizes: [${requested.join(', ')}]`);
    }
  } else if (sameAutoPad) {
    const [padTop, padBottom] = computeSamePad(inH!, strides[0], kH, dilations[0], autoPad);
    const [padLeft, padRight] = computeSamePad(inW!, strides[1], kW, dilations[1], autoPad);
    pads = [padTop, padLeft, padBottom, padRight];
  }

  // ONNX pads [top, left, bottom, right] → WebNN padding [top, bottom, left, right]
  if (pads.some((p) => p !== 0)) opts.push(`padding: [${pads[0]}, ${pads[2]}, ${pads[1]}, ${pads[3]}]`);
  if (strides.some((s) => s !== 1)) opts.push(`strides: [${strides.join(', ')}]`);
  if (dilations.some((d) => d !== 1)) opts.push(`dilations: [${dilations.join(', ')}]`);
  const group = Number(node.attributes.group ?? 1);
  if (group > 1) opts.push(`groups: ${group}`);
  // ConvInteger's input 2 is x_zero_point, not a bias
  if (!isConvInteger && hasInput(node, 2)) opts.push(`bias: ${emitter.ref(node.inputs[2])}`);
  const optsStr = opts.length > 0 ? `, { ${opts.join(', ')} }` : '';

  const result = is1d ? `${output}_y4d` : output;

  if (isConvInteger) {
    // ConvInteger: dequantize x and w → conv2d → cast(int32)
    // DEVIATION from ORT: x uses cast+sub instead of dequantizeLinear because x_zero_point may come from
    // DynamicQuantizeLinear on a tensor whose rank is absent from value_info. dequantize(x, 1.0, zp) ≡ cast(x) − cast(zp).
    const castX = `${output}_cast_x`;
    emitter.line(`const ${castX} = builder.cast(${input}, 'float32');`);
    let dequantX = castX;
    if (hasInput(node, 2)) {
      emitter.line(`const ${output}_cast_x_zp = builder.cast(${emitter.ref(node.inputs[2])}, 'float32');`);
      dequantX = `${output}_dequant_x`;
      emitter.line(`const ${dequantX} = builder.sub(${castX}, ${output}_cast_x_zp);`);
    }

    // w: dequantizeLinear(w, 1.0, w_zero_point); a 1-D (per-output-channel) zero point goes on the O axis of OIHW.
    const wTargetShape = new Array(spatialWeight.length).fill(1);
    let wZp: string;
    const inputDtype = emitter.tensorDataType(node.inputs[0]) ?? 'uint8';
    if (hasInput(node, 3)) {
      const wZpShape = staticShape(emitter, node.inputs[3]);
      if (wZpShape && wZpShape.length === 1) wTargetShape[0] = spatialWeight[0];
      wZp = `${output}_w_zp`;
      emitter.line(`const ${wZp} = builder.reshape(${emitter.ref(node.inputs[3])}, [${wTargetShape.join(', ')}]);`);
    } else {
      wZp = `${output}_w_zp`;
      const arrayType = inputDtype === 'int8' ? 'Int8Array' : 'Uint8Array';
      emitter.line(`const ${wZp} = builder.constant({ dataType: '${inputDtype}', shape: [${wTargetShape.join(', ')}] }, new ${arrayType}([0]));`);
    }
    emitter.line(`const ${output}_w_scale = builder.constant({ dataType: 'float32', shape: [${wTargetShape.join(', ')}] }, new Float32Array(${wTargetShape.reduce((a, b) => a * b, 1)}).fill(1));`);
    emitter.line(`const ${output}_dequant_w = builder.dequantizeLinear(${weight}, ${output}_w_scale, ${wZp});`);
    emitter.line(`const ${output}_conv = builder.${webnnOp}(${dequantX}, ${output}_dequant_w${optsStr});`);
    emitter.line(`const ${result} = builder.cast(${output}_conv, 'int32');`);
  } else {
    emitter.line(`const ${result} = builder.${webnnOp}(${input}, ${weight}${optsStr});`);
  }

  if (is1d) emitter.line(`const ${output} = builder.reshape(${result}, [${outputShape!.join(', ')}]);`);
}

registerOnnxOps(['Conv', 'ConvInteger', 'ConvTranspose'], emitConv);
