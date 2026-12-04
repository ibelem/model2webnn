// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/gemm_op_builder.cc
// Maps ONNX Gemm → gemm, MatMul → matmul, MatMulInteger → dequantize + matmul + cast(int32)

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOps } from '../registry.js';
import { emitUnsupported, hasInput, staticShape } from './attention_helper.js';

/**
 * Dequantize a MatMulInteger operand: cast(x) − cast(zero_point), which equals dequantizeLinear(x, 1.0, zp).
 * DEVIATION from ORT: ORT calls dequantizeLinear, which needs scale/zero_point of the input's rank; A and B can be
 * outputs of DynamicQuantizeLinear whose rank is absent from value_info, so cast+sub is used instead.
 * A 1-D zero_point is reshaped like ORT's ProcessZeroPointAndScale so it broadcasts per-row (A) or per-column (B).
 */
function emitDequantizeOperand(
  emitter: CodeEmitter,
  prefix: string,
  value: string,
  shape: number[] | null,
  zeroPoint: { name: string; shape: number[] | null } | null,
): string {
  const cast = `${prefix}_cast`;
  emitter.line(`const ${cast} = builder.cast(${value}, 'float32');`);
  if (!zeroPoint) return cast;

  let zp = emitter.ref(zeroPoint.name);
  if (shape && zeroPoint.shape && zeroPoint.shape.length === 1 && zeroPoint.shape[0] !== 1 && shape.length > 1) {
    // [M] for A [M, K] → [M, 1]; [N] for B [K, N] → [1, N]
    const target = new Array(shape.length).fill(1);
    if (zeroPoint.shape[0] === shape[0]) target[0] = zeroPoint.shape[0];
    else target[target.length - 1] = zeroPoint.shape[0];
    emitter.line(`const ${prefix}_zp_r = builder.reshape(${zp}, [${target.join(', ')}]);`);
    zp = `${prefix}_zp_r`;
  }
  emitter.line(`const ${prefix}_zp_cast = builder.cast(${zp}, 'float32');`);
  emitter.line(`const ${prefix}_dequant = builder.sub(${cast}, ${prefix}_zp_cast);`);
  return `${prefix}_dequant`;
}

function emitGemm(node: NodeIR, emitter: CodeEmitter): void {
  const aShape = emitter.tensorShape(node.inputs[0]);
  const bShape = emitter.tensorShape(node.inputs[1]);
  if (aShape && aShape.some((d) => d === 0)) return emitUnsupported(node, emitter, 'A must be non-empty');
  if (bShape && bShape.some((d) => d === 0)) return emitUnsupported(node, emitter, 'B must be non-empty');

  let a = emitter.ref(node.inputs[0]);
  let b = emitter.ref(node.inputs[1]);
  const output = emitter.declare(node.outputs[0]);

  if (node.opType === 'Gemm') {
    if ((aShape && aShape.length !== 2) || (bShape && bShape.length !== 2)) {
      return emitUnsupported(node, emitter, 'A and B must be 2D for Gemm');
    }
    const opts: string[] = [];
    if (Number(node.attributes.transA ?? 0) === 1) opts.push('aTranspose: true');
    if (Number(node.attributes.transB ?? 0) === 1) opts.push('bTranspose: true');
    const alpha = Number(node.attributes.alpha ?? 1);
    const beta = Number(node.attributes.beta ?? 1);
    if (alpha !== 1) opts.push(`alpha: ${alpha}`);
    if (hasInput(node, 2)) {
      opts.push(`c: ${emitter.ref(node.inputs[2])}`);
      if (beta !== 1) opts.push(`beta: ${beta}`);
    }
    const optsStr = opts.length > 0 ? `, { ${opts.join(', ')} }` : '';
    emitter.line(`const ${output} = builder.gemm(${a}, ${b}${optsStr});`);
    return;
  }

  // MatMul / MatMulInteger accept 1-D inputs; WebNN matmul needs rank >= 2.
  const aRank = aShape?.length ?? 2;
  const bRank = bShape?.length ?? 2;
  const is1d = aRank === 1 || bRank === 1;
  let aStatic = staticShape(emitter, node.inputs[0]);
  let bStatic = staticShape(emitter, node.inputs[1]);
  if ((aRank === 1 && !aStatic) || (bRank === 1 && !bStatic)) {
    return emitUnsupported(node, emitter, '1-D inputs need a static shape');
  }
  const outShape = is1d ? staticShape(emitter, node.outputs[0]) : null;
  if (is1d && !outShape) return emitUnsupported(node, emitter, '1-D inputs need a static output shape');
  if (aRank === 1) {
    aStatic = [1, ...aStatic!];
    emitter.line(`const ${output}_a_r = builder.reshape(${a}, [${aStatic.join(', ')}]);`);
    a = `${output}_a_r`;
  }
  if (bRank === 1) {
    bStatic = [...bStatic!, 1];
    emitter.line(`const ${output}_b_r = builder.reshape(${b}, [${bStatic.join(', ')}]);`);
    b = `${output}_b_r`;
  }

  let result = output;
  if (is1d) result = `${output}_mm`;

  if (node.opType === 'MatMul') {
    emitter.line(`const ${result} = builder.matmul(${a}, ${b});`);
  } else {
    // MatMulInteger: dequantize A and B → matmul → cast(int32)
    const zp = (i: number) => (hasInput(node, i)
      ? { name: node.inputs[i], shape: staticShape(emitter, node.inputs[i]) }
      : null);
    const dequantA = emitDequantizeOperand(emitter, `${output}_a`, a, aStatic, zp(2));
    const dequantB = emitDequantizeOperand(emitter, `${output}_b`, b, bStatic, zp(3));
    emitter.line(`const ${output}_matmul = builder.matmul(${dequantA}, ${dequantB});`);
    emitter.line(`const ${result} = builder.cast(${output}_matmul, 'int32');`);
  }

  if (is1d) {
    emitter.line(`const ${output} = builder.reshape(${result}, [${outShape!.join(', ')}]);`);
  }
}

registerOnnxOps(['Gemm', 'MatMul', 'MatMulInteger'], emitGemm);
