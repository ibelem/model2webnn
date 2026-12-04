// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/matMulNBits_op_builder.cc
// ONNX MatMulNBits → dequantizeLinear + reshape [+ slice] + transpose + matmul [+ add bias]
//
// Before this emitter runs, fixQuantizedConstants() (in index.ts) has reinterpreted the constants:
//   4-bit: B uint8 [N, n_blocks, blob] → uint4 [N, n_blocks, blob * 2], zero_points → uint4 [N, n_blocks, 1]
//   8-bit: B stays uint8 [N, n_blocks, block_size], zero_points → uint8 [N, n_blocks, 1]

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { emitUnsupported, hasInput, staticShape } from './attention_helper.js';

function emitMatMulNBits(node: NodeIR, emitter: CodeEmitter): void {
  const bits = Number(node.attributes.bits ?? 4);
  if (bits !== 4 && bits !== 8) return emitUnsupported(node, emitter, `bits=${bits} is not supported`);
  if (hasInput(node, 4)) return emitUnsupported(node, emitter, 'g_idx is not supported');
  if (!emitter.isConstant(node.inputs[1])) return emitUnsupported(node, emitter, 'B must be a constant');
  if (hasInput(node, 3) && !emitter.isConstant(node.inputs[3])) {
    return emitUnsupported(node, emitter, 'zero_points must be a constant');
  }
  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') {
    return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  }
  const bShape = staticShape(emitter, node.inputs[1]);
  if (!bShape || bShape.length !== 3) return emitUnsupported(node, emitter, 'B must have a static [N, n_blocks, blob] shape');

  const K = Number(node.attributes.K ?? 0);
  const N = Number(node.attributes.N ?? 0);
  const blockSize = Number(node.attributes.block_size ?? 32);
  const nBlocks = bShape[1];

  const inputA = emitter.ref(node.inputs[0]);
  const b = emitter.ref(node.inputs[1]);
  const scales = emitter.ref(node.inputs[2]);
  const output = emitter.declare(node.outputs[0]);
  emitter.comment(`MatMulNBits — K=${K}, N=${N}, bits=${bits}, block_size=${blockSize}`);

  const scalesReshaped = `${output}_scales_r`;
  emitter.line(`const ${scalesReshaped} = builder.reshape(${scales}, [${N}, ${nBlocks}, 1]);`);

  let zeroPoint: string;
  if (hasInput(node, 3)) {
    zeroPoint = emitter.ref(node.inputs[3]);
  } else {
    zeroPoint = `${output}_default_zp`;
    const count = N * nBlocks;
    if (bits === 4) {
      // uint4 default 8, two nibbles per byte (0x88)
      emitter.line(`const ${zeroPoint} = builder.constant({ dataType: 'uint4', shape: [${N}, ${nBlocks}, 1] }, new Uint8Array(${Math.ceil(count / 2)}).fill(0x88));`);
    } else {
      emitter.line(`const ${zeroPoint} = builder.constant({ dataType: 'uint8', shape: [${N}, ${nBlocks}, 1] }, new Uint8Array(${count}).fill(128));`);
    }
  }

  const dq = `${output}_dq`;
  emitter.line(`const ${dq} = builder.dequantizeLinear(${b}, ${scalesReshaped}, ${zeroPoint});`);

  // K is padded up to n_blocks * block_size when it is not a multiple of block_size.
  const paddedK = nBlocks * blockSize;
  let dqReshaped = `${output}_dq_r`;
  emitter.line(`const ${dqReshaped} = builder.reshape(${dq}, [${N}, ${paddedK}]);`);
  if (paddedK !== K) {
    emitter.line(`const ${output}_dq_s = builder.slice(${dqReshaped}, [0, 0], [${N}, ${K}]);`);
    dqReshaped = `${output}_dq_s`;
  }

  const dqTransposed = `${output}_dq_t`;
  emitter.line(`const ${dqTransposed} = builder.transpose(${dqReshaped}, { permutation: [1, 0] });`);

  if (hasInput(node, 5)) {
    emitter.line(`const ${output}_mm = builder.matmul(${inputA}, ${dqTransposed});`);
    emitter.line(`const ${output} = builder.add(${output}_mm, ${emitter.ref(node.inputs[5])});`);
  } else {
    emitter.line(`const ${output} = builder.matmul(${inputA}, ${dqTransposed});`);
  }
}

registerOnnxOp('MatMulNBits', emitMatMulNBits);
