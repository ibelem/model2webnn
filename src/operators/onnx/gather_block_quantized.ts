// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/gatherBlockQuantized_op_builder.cc
// ONNX GatherBlockQuantized → dequantizeLinear + gather
//
// fixQuantizedConstants() (in index.ts) has already relabeled uint8-packed 4-bit data / zero_points as uint4
// (last dim of data doubled, zero_points given the scales shape) when ORT's conditions hold.

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { emitUnsupported, hasInput, staticShape } from './attention_helper.js';

function emitGatherBlockQuantized(node: NodeIR, emitter: CodeEmitter): void {
  const bits = Number(node.attributes.bits ?? 4);
  const blockSize = Number(node.attributes.block_size ?? 128);
  if (bits !== 4 && bits !== 8) return emitUnsupported(node, emitter, 'only bits 4 or 8 are supported');
  if (blockSize < 16 || (blockSize & (blockSize - 1)) !== 0) {
    return emitUnsupported(node, emitter, 'block_size must be a power of 2 and not less than 16');
  }

  const inputType = emitter.tensorDataType(node.inputs[0]);
  // uint8-packed 4-bit data that was not relabeled as uint4 (non-constant data/zero_points or inner quantize axis)
  if (inputType === 'uint8' && bits === 4) {
    return emitUnsupported(node, emitter, 'packed 4-bit data requires constant data/zero_points and a last-axis quantize_axis');
  }

  const dataShape = staticShape(emitter, node.inputs[0]);
  const scalesShape = staticShape(emitter, node.inputs[2]);
  if (!dataShape || !scalesShape) return emitUnsupported(node, emitter, 'data and scales shapes must be static');
  if (dataShape.length !== scalesShape.length) return emitUnsupported(node, emitter, 'data and scales must have the same rank');

  let gatherAxis = Number(node.attributes.gather_axis ?? 0);
  if (gatherAxis < 0) gatherAxis += dataShape.length;

  const input = emitter.ref(node.inputs[0]);
  const indices = emitter.ref(node.inputs[1]);
  const scales = emitter.ref(node.inputs[2]);
  const output = emitter.declare(node.outputs[0]);
  emitter.comment(`GatherBlockQuantized — bits=${bits}, gather_axis=${gatherAxis}`);

  // dequantizeLinear requires zero_point to have the scales shape
  let zeroPoint: string;
  if (hasInput(node, 3)) {
    zeroPoint = emitter.ref(node.inputs[3]);
  } else {
    zeroPoint = `${output}_default_zp`;
    const count = scalesShape.reduce((a, b) => a * b, 1);
    const shape = scalesShape.join(', ');
    if (inputType === 'uint4') {
      // Reinterpreted uint8-packed data: default zero point 8, two nibbles per byte
      emitter.line(`const ${zeroPoint} = builder.constant({ dataType: 'uint4', shape: [${shape}] }, new Uint8Array(${Math.ceil(count / 2)}).fill(0x88));`);
    } else if (inputType === 'int4') {
      emitter.line(`const ${zeroPoint} = builder.constant({ dataType: 'int4', shape: [${shape}] }, new Uint8Array(${Math.ceil(count / 2)}));`);
    } else {
      // uint8 data: default zero point is 128
      emitter.line(`const ${zeroPoint} = builder.constant({ dataType: 'uint8', shape: [${shape}] }, new Uint8Array(${count}).fill(128));`);
    }
  }

  const dequantized = `${output}_dq`;
  emitter.line(`const ${dequantized} = builder.dequantizeLinear(${input}, ${scales}, ${zeroPoint});`);
  emitter.line(`const ${output} = builder.gather(${dequantized}, ${indices}, { axis: ${gatherAxis} });`);
}

registerOnnxOp('GatherBlockQuantized', emitGatherBlockQuantized);
