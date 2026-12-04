// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/activation_op_builder.cc
// 1:1 WebNN mapping for activation operations.

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOps } from '../registry.js';
import { emitConstant, emitUnsupported } from './attention_helper.js';

// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))); float16 runs in float32 to avoid overflow in x^3.
function emitTanhGelu(node: NodeIR, emitter: CodeEmitter, input: string, output: string): void {
  const dataType = emitter.tensorDataType(node.inputs[0]) ?? 'float32';
  if (dataType !== 'float32' && dataType !== 'float16') {
    return emitUnsupported(node, emitter, `unsupported data type ${dataType}`);
  }
  const half16 = dataType === 'float16';
  const v = (s: string) => `${output}_${s}`;
  let x = input;
  if (half16) {
    x = v('x32');
    emitter.line(`const ${x} = builder.cast(${input}, 'float32');`);
  }
  emitConstant(emitter, v('c0'), 'float32', [], [0.044715]);
  emitConstant(emitter, v('c1'), 'float32', [], [0.7978845608028654]);
  emitConstant(emitter, v('half'), 'float32', [], [0.5]);
  emitConstant(emitter, v('one'), 'float32', [], [1]);
  emitter.line(`const ${v('x2')} = builder.mul(${x}, ${x});`);
  emitter.line(`const ${v('x3')} = builder.mul(${v('x2')}, ${x});`);
  emitter.line(`const ${v('cubic')} = builder.mul(${v('x3')}, ${v('c0')});`);
  emitter.line(`const ${v('inner')} = builder.mul(builder.add(${x}, ${v('cubic')}), ${v('c1')});`);
  emitter.line(`const ${v('tanh')} = builder.tanh(${v('inner')});`);
  emitter.line(`const ${v('xhalf')} = builder.mul(${x}, ${v('half')});`);
  const result = half16 ? v('y32') : output;
  emitter.line(`const ${result} = builder.mul(${v('xhalf')}, builder.add(${v('tanh')}, ${v('one')}));`);
  if (half16) emitter.line(`const ${output} = builder.cast(${result}, 'float16');`);
}

function emitActivation(node: NodeIR, emitter: CodeEmitter): void {
  const input = emitter.ref(node.inputs[0]);
  const output = emitter.declare(node.outputs[0]);

  switch (node.opType) {
    case 'Relu':
      emitter.line(`const ${output} = builder.relu(${input});`);
      break;
    case 'Sigmoid':
      emitter.line(`const ${output} = builder.sigmoid(${input});`);
      break;
    case 'Tanh':
      emitter.line(`const ${output} = builder.tanh(${input});`);
      break;
    case 'Elu': {
      const alpha = (node.attributes.alpha as number) ?? 1.0;
      emitter.line(`const ${output} = builder.elu(${input}, { alpha: ${alpha} });`);
      break;
    }
    case 'Gelu': {
      const approximate = String(node.attributes.approximate ?? 'none');
      if (approximate === 'none') {
        emitter.line(`const ${output} = builder.gelu(${input});`);
      } else if (approximate === 'tanh') {
        emitTanhGelu(node, emitter, input, output);
      } else {
        emitUnsupported(node, emitter, `unsupported approximate attribute '${approximate}'`);
      }
      break;
    }
    case 'HardSigmoid': {
      const alpha = (node.attributes.alpha as number) ?? 0.2;
      const beta = (node.attributes.beta as number) ?? 0.5;
      emitter.line(`const ${output} = builder.hardSigmoid(${input}, { alpha: ${alpha}, beta: ${beta} });`);
      break;
    }
    case 'HardSwish':
      emitter.line(`const ${output} = builder.hardSwish(${input});`);
      break;
    case 'LeakyRelu': {
      const alpha = (node.attributes.alpha as number) ?? 0.01;
      emitter.line(`const ${output} = builder.leakyRelu(${input}, { alpha: ${alpha} });`);
      break;
    }
    case 'Softplus':
      emitter.line(`const ${output} = builder.softplus(${input});`);
      break;
    case 'Softsign':
      emitter.line(`const ${output} = builder.softsign(${input});`);
      break;
    default:
      emitter.comment(`TODO: Unsupported activation: ${node.opType}`);
  }
}

registerOnnxOps(
  [
    'Relu', 'Sigmoid', 'Tanh', 'Elu', 'Gelu', 'HardSigmoid',
    'HardSwish', 'LeakyRelu', 'Softplus', 'Softsign',
  ],
  emitActivation,
);
