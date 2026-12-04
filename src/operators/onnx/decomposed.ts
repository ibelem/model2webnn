// Decompositions of ONNX ops that have no WebNN primitive.
// Ported from: reference/rustnn/onnx2webnn/src/onnx/ops/{activation,elementwise,misc,normalization,conversion}.rs

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { emitConstant, emitUnsupported, staticShape } from './attention_helper.js';

function floatType(emitter: CodeEmitter, tensorName: string): 'float32' | 'float16' | null {
  const dataType = emitter.tensorDataType(tensorName) ?? 'float32';
  return dataType === 'float32' || dataType === 'float16' ? dataType : null;
}

/** Elementwise float ops: declares the output, creates scalar constants in the input type. */
function floatOp(
  build: (ctx: { x: string; out: string; dt: string; v: (s: string) => string; c: (s: string, value: number) => string }, emitter: CodeEmitter, node: NodeIR) => void,
): (node: NodeIR, emitter: CodeEmitter) => void {
  return (node, emitter) => {
    const dt = floatType(emitter, node.inputs[0]);
    if (!dt) return emitUnsupported(node, emitter, 'unsupported data type');
    const x = emitter.ref(node.inputs[0]);
    const out = emitter.declare(node.outputs[0]);
    const v = (s: string) => `${out}_${s}`;
    const c = (s: string, value: number) => {
      emitConstant(emitter, v(s), dt, [], [value]);
      return v(s);
    };
    build({ x, out, dt, v, c }, emitter, node);
  };
}

const attr = (node: NodeIR, name: string, fallback: number): number => Number(node.attributes[name] ?? fallback);

// exp(x) and exp(-x)
function expPair(ctx: { x: string; v: (s: string) => string }, emitter: CodeEmitter): [string, string] {
  emitter.line(`const ${ctx.v('exp_pos')} = builder.exp(${ctx.x});`);
  emitter.line(`const ${ctx.v('neg')} = builder.neg(${ctx.x});`);
  emitter.line(`const ${ctx.v('exp_neg')} = builder.exp(${ctx.v('neg')});`);
  return [ctx.v('exp_pos'), ctx.v('exp_neg')];
}

registerOnnxOp('Sinh', floatOp((ctx, e) => {
  const [p, n] = expPair(ctx, e);
  const half = ctx.c('half', 0.5);
  e.line(`const ${ctx.out} = builder.mul(builder.sub(${p}, ${n}), ${half});`);
}));

registerOnnxOp('Cosh', floatOp((ctx, e) => {
  const [p, n] = expPair(ctx, e);
  const half = ctx.c('half', 0.5);
  e.line(`const ${ctx.out} = builder.mul(builder.add(${p}, ${n}), ${half});`);
}));

// log(x + sqrt(x^2 + 1))
registerOnnxOp('Asinh', floatOp((ctx, e) => {
  const one = ctx.c('one', 1);
  e.line(`const ${ctx.out} = builder.log(builder.add(${ctx.x}, builder.sqrt(builder.add(builder.mul(${ctx.x}, ${ctx.x}), ${one}))));`);
}));

// log(x + sqrt(x^2 - 1))
registerOnnxOp('Acosh', floatOp((ctx, e) => {
  const one = ctx.c('one', 1);
  e.line(`const ${ctx.out} = builder.log(builder.add(${ctx.x}, builder.sqrt(builder.sub(builder.mul(${ctx.x}, ${ctx.x}), ${one}))));`);
}));

// 0.5 * log((1 + x) / (1 - x))
registerOnnxOp('Atanh', floatOp((ctx, e) => {
  const one = ctx.c('one', 1);
  const half = ctx.c('half', 0.5);
  e.line(`const ${ctx.out} = builder.mul(${half}, builder.log(builder.div(builder.add(${one}, ${ctx.x}), builder.sub(${one}, ${ctx.x}))));`);
}));

// x * sigmoid(alpha * x)
registerOnnxOp('Swish', floatOp((ctx, e, node) => {
  const alpha = attr(node, 'alpha', 1);
  let scaled = ctx.x;
  if (alpha !== 1) {
    scaled = ctx.v('scaled');
    e.line(`const ${scaled} = builder.mul(${ctx.x}, ${ctx.c('alpha', alpha)});`);
  }
  e.line(`const ${ctx.out} = builder.mul(${ctx.x}, builder.sigmoid(${scaled}));`);
}));

// x * tanh(softplus(x))
registerOnnxOp('Mish', floatOp((ctx, e) => {
  e.line(`const ${ctx.out} = builder.mul(${ctx.x}, builder.tanh(builder.softplus(${ctx.x})));`);
}));

// x > 0 ? x : alpha * (exp(x / alpha) - 1)
registerOnnxOp('Celu', floatOp((ctx, e, node) => {
  const alpha = ctx.c('alpha', attr(node, 'alpha', 1));
  const one = ctx.c('one', 1);
  const zero = ctx.c('zero', 0);
  e.line(`const ${ctx.v('neg_branch')} = builder.mul(${alpha}, builder.sub(builder.exp(builder.div(${ctx.x}, ${alpha})), ${one}));`);
  e.line(`const ${ctx.out} = builder.where(builder.greater(${ctx.x}, ${zero}), ${ctx.x}, ${ctx.v('neg_branch')});`);
}));

// gamma * elu(x, alpha)
registerOnnxOp('Selu', floatOp((ctx, e, node) => {
  const alpha = attr(node, 'alpha', 1.6732632423543773);
  const gamma = ctx.c('gamma', attr(node, 'gamma', 1.0507010298910828));
  e.line(`const ${ctx.out} = builder.mul(${gamma}, builder.elu(${ctx.x}, { alpha: ${alpha} }));`);
}));

// x > alpha ? x : 0
registerOnnxOp('ThresholdedRelu', floatOp((ctx, e, node) => {
  const alpha = ctx.c('alpha', attr(node, 'alpha', 1));
  const zero = ctx.c('zero', 0);
  e.line(`const ${ctx.out} = builder.where(builder.greater(${ctx.x}, ${alpha}), ${ctx.x}, ${zero});`);
}));

// x < -lambd ? x + bias : x > lambd ? x - bias : 0
registerOnnxOp('Shrink', floatOp((ctx, e, node) => {
  const lambd = attr(node, 'lambd', 0.5);
  const bias = ctx.c('bias', attr(node, 'bias', 0));
  const upper = ctx.c('lambd', lambd);
  const lower = ctx.c('neg_lambd', -lambd);
  const zero = ctx.c('zero', 0);
  e.line(`const ${ctx.v('low')} = builder.where(builder.lesser(${ctx.x}, ${lower}), builder.add(${ctx.x}, ${bias}), ${zero});`);
  e.line(`const ${ctx.out} = builder.where(builder.greater(${ctx.x}, ${upper}), builder.sub(${ctx.x}, ${bias}), ${ctx.v('low')});`);
}));

// x - logSumExp(x, axis)
registerOnnxOp('LogSoftmax', (node, emitter) => {
  const shape = emitter.tensorShape(node.inputs[0]);
  if (!shape) return emitUnsupported(node, emitter, 'input shape is unknown');
  let axis = attr(node, 'axis', -1);
  if (axis < 0) axis += shape.length;
  const x = emitter.ref(node.inputs[0]);
  const out = emitter.declare(node.outputs[0]);
  emitter.line(`const ${out}_lse = builder.reduceLogSumExp(${x}, { axes: [${axis}], keepDimensions: true });`);
  emitter.line(`const ${out} = builder.sub(${x}, ${out}_lse);`);
});

// one-hot of the first maximum along axis
registerOnnxOp('Hardmax', (node, emitter) => {
  const shape = staticShape(emitter, node.inputs[0]);
  if (!shape || shape.length === 0) return emitUnsupported(node, emitter, 'input must have a static non-scalar shape');
  const dt = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  let axis = attr(node, 'axis', -1);
  if (axis < 0) axis += shape.length;
  const x = emitter.ref(node.inputs[0]);
  const out = emitter.declare(node.outputs[0]);

  let argmaxInput = x;
  if (dt === 'float16') {
    argmaxInput = `${out}_x32`;
    emitter.line(`const ${argmaxInput} = builder.cast(${x}, 'float32');`);
  }
  const positionsShape = shape.map((_, i) => (i === axis ? shape[axis] : 1));
  emitter.line(`const ${out}_argmax = builder.argMax(${argmaxInput}, ${axis}, { keepDimensions: true });`);
  emitConstant(emitter, `${out}_positions`, 'int32', positionsShape, Array.from({ length: shape[axis] }, (_, i) => i));
  emitter.line(`const ${out}_mask = builder.equal(${out}_positions, ${out}_argmax);`);
  emitter.line(`const ${out} = builder.cast(${out}_mask, '${dt}');`);
});

// Variadic add
registerOnnxOp('Sum', (node, emitter) => {
  const inputs = node.inputs.filter((n) => n !== '').map((n) => emitter.ref(n));
  const out = emitter.declare(node.outputs[0]);
  if (inputs.length === 1) {
    emitter.line(`const ${out} = ${inputs[0]};`);
    return;
  }
  let acc = inputs[0];
  inputs.slice(1).forEach((rhs, i) => {
    const name = i === inputs.length - 2 ? out : `${out}_acc${i}`;
    emitter.line(`const ${name} = builder.add(${acc}, ${rhs});`);
    acc = name;
  });
});

// Cast to the data type of the second input
registerOnnxOp('CastLike', (node, emitter) => {
  const target = emitter.tensorDataType(node.inputs[1]);
  if (!target) return emitUnsupported(node, emitter, 'target data type is unknown');
  const x = emitter.ref(node.inputs[0]);
  const out = emitter.declare(node.outputs[0]);
  emitter.line(`const ${out} = builder.cast(${x}, '${target}');`);
});

// a - b * q, q = floor(a / b) for fmod=0, trunc(a / b) for fmod=1
registerOnnxOp('Mod', (node, emitter) => {
  const fmod = attr(node, 'fmod', 0);
  if (fmod !== 0 && fmod !== 1) return emitUnsupported(node, emitter, `unsupported fmod=${fmod}`);
  const dt = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  const a = emitter.ref(node.inputs[0]);
  const b = emitter.ref(node.inputs[1]);
  const out = emitter.declare(node.outputs[0]);

  emitter.line(`const ${out}_div = builder.div(${a}, ${b});`);
  let q = `${out}_div`;
  if (dt === 'float32' || dt === 'float16') {
    if (fmod === 0) {
      emitter.line(`const ${out}_q = builder.floor(${q});`);
    } else {
      emitter.line(`const ${out}_absfloor = builder.floor(builder.abs(${q}));`);
      emitter.line(`const ${out}_q = builder.mul(builder.sign(${q}), ${out}_absfloor);`);
    }
    q = `${out}_q`;
  }
  // Integer div already truncates; that equals floor only when the operands have the same sign.
  emitter.line(`const ${out} = builder.sub(${a}, builder.mul(${b}, ${q}));`);
});
