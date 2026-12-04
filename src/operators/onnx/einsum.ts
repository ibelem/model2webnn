// Ported from: reference/microsoft/onnxruntime/onnxruntime/core/providers/webnn/builders/impl/einsum_op_builder.cc
// ONNX Einsum → mul / reduceSum / transpose / diagonal (triangular) for one input,
// reduceSum / transpose / reshape / matmul for two inputs. Ellipsis and more than two inputs are unsupported.
//
// DEVIATION: the pairwise case is a cleaner restatement of ORT's batch / a-free / b-free / contract classification:
// A is laid out [batch, M, K], B as [batch, K, N] (batch/M/K/N flattened), so the result is one rank-3 matmul.

import type { NodeIR } from '../../ir/graph.js';
import type { CodeEmitter } from '../registry.js';
import { registerOnnxOp } from '../registry.js';
import { emitUnsupported, staticShape } from './attention_helper.js';

interface ParsedEquation {
  inputs: string[]; // labels per operand
  output: string; // labels of the result
}

function parseEquation(equation: string): ParsedEquation | null {
  const eq = equation.replace(/\s/g, '');
  if (/[^a-zA-Z,\->]/.test(eq)) return null; // ellipsis and anything else
  const arrow = eq.indexOf('->');
  const lhs = arrow === -1 ? eq : eq.slice(0, arrow);
  const inputs = lhs.split(',');
  if (inputs.some((s) => s === '' && inputs.length > 1) || (arrow !== -1 && eq.indexOf('->', arrow + 1) !== -1)) return null;
  let output: string;
  if (arrow === -1) {
    // implicit output: labels that occur once, in ASCII order (so 'Z' < 'a')
    const counts = new Map<string, number>();
    for (const l of inputs.join('')) counts.set(l, (counts.get(l) ?? 0) + 1);
    output = [...counts].filter(([, n]) => n === 1).map(([l]) => l).sort().join('');
  } else {
    output = eq.slice(arrow + 2);
    if ([...output].some((l) => !lhs.includes(l)) || new Set(output).size !== output.length) return null;
  }
  return { inputs, output };
}

const prod = (xs: number[]) => xs.reduce((a, b) => a * b, 1);

/** Emit reduceSum / transpose / reshape lines; returns the new variable name. */
class Chain {
  constructor(private emitter: CodeEmitter, private prefix: string) {}
  private n = 0;
  next(): string {
    return `${this.prefix}_${this.n++}`;
  }
  reduceSum(x: string, axes: number[]): string {
    const out = this.next();
    this.emitter.line(`const ${out} = builder.reduceSum(${x}, { axes: [${axes.join(', ')}] });`);
    return out;
  }
  transpose(x: string, perm: number[]): string {
    if (perm.every((p, i) => p === i)) return x;
    const out = this.next();
    this.emitter.line(`const ${out} = builder.transpose(${x}, { permutation: [${perm.join(', ')}] });`);
    return out;
  }
  reshape(x: string, from: number[], to: number[]): string {
    if (from.length === to.length && from.every((d, i) => d === to[i])) return x;
    const out = this.next();
    this.emitter.line(`const ${out} = builder.reshape(${x}, [${to.join(', ')}]);`);
    return out;
  }
}

function emitEinsum(node: NodeIR, emitter: CodeEmitter): void {
  const equation = String(node.attributes.equation ?? ' ');
  const parsed = parseEquation(equation);
  if (!parsed) return emitUnsupported(node, emitter, `cannot parse equation '${equation}' (ellipsis is unsupported)`);
  if (parsed.inputs.length !== node.inputs.length) return emitUnsupported(node, emitter, 'operand count does not match the equation');
  if (node.inputs.length > 2) return emitUnsupported(node, emitter, 'only up to two inputs are supported');

  const shapes = node.inputs.map((n) => staticShape(emitter, n));
  if (shapes.some((s) => !s)) return emitUnsupported(node, emitter, 'input shapes must be static');
  parsed.inputs.forEach((labels, i) => {
    if (labels.length !== shapes[i]!.length) shapes[i] = null;
  });
  if (shapes.some((s) => !s)) return emitUnsupported(node, emitter, 'equation rank does not match the input rank');

  // label → dimension
  const dims = new Map<string, number>();
  for (let i = 0; i < parsed.inputs.length; i++) {
    for (let j = 0; j < parsed.inputs[i].length; j++) {
      const label = parsed.inputs[i][j];
      const d = shapes[i]![j];
      const prev = dims.get(label);
      if (prev !== undefined && prev !== d) {
        return emitUnsupported(node, emitter, `label '${label}' has conflicting dimensions`);
      }
      dims.set(label, Math.max(prev ?? 1, d));
    }
  }

  const output = emitter.declare(node.outputs[0]);
  const chain = new Chain(emitter, `${output}_e`);
  const outLabels = parsed.output;
  emitter.comment(`Einsum: ${equation}`);

  const finish = (x: string): void => emitter.line(`const ${output} = ${x};`);

  if (node.inputs.length === 1) {
    let x = emitter.ref(node.inputs[0]);
    let labels = parsed.inputs[0];

    const repeated = [...new Set([...labels].filter((l, i) => labels.indexOf(l) !== i))];
    if (repeated.length > 1 || (repeated.length === 1 && labels.split(repeated[0]).length !== 3)) {
      return emitUnsupported(node, emitter, 'only a single repeated label (one diagonal) is supported');
    }
    if (repeated.length === 1) {
      // Diagonal: move the two axes last, keep the main diagonal with triu+tril, collapse with reduceSum
      const d = repeated[0];
      const first = labels.indexOf(d);
      const second = labels.lastIndexOf(d);
      const rank = labels.length;
      const perm = [...Array(rank).keys()].filter((i) => i !== first && i !== second).concat([first, second]);
      x = chain.transpose(x, perm);
      const upper = chain.next();
      emitter.line(`const ${upper} = builder.triangular(${x});`);
      const lower = chain.next();
      emitter.line(`const ${lower} = builder.triangular(${upper}, { upper: false });`);
      // keep the shorter side: sum over the rows when there are more rows than columns
      x = chain.reduceSum(lower, [shapes[0]![first] > shapes[0]![second] ? rank - 2 : rank - 1]);
      labels = perm.slice(0, rank - 2).map((i) => labels[i]).join('') + d;
    }

    if ([...outLabels].some((l) => !labels.includes(l))) return emitUnsupported(node, emitter, 'output label missing from the input');
    const reduceAxes = [...labels].map((l, i) => (outLabels.includes(l) ? -1 : i)).filter((i) => i >= 0);
    if (reduceAxes.length > 0) {
      x = chain.reduceSum(x, reduceAxes);
      labels = [...labels].filter((l) => outLabels.includes(l)).join('');
    }
    x = chain.transpose(x, [...outLabels].map((l) => labels.indexOf(l)));
    return finish(x);
  }

  // Two inputs
  const [labelsA, labelsB] = parsed.inputs;
  if (new Set(labelsA).size !== labelsA.length || new Set(labelsB).size !== labelsB.length) {
    return emitUnsupported(node, emitter, 'repeated labels within one operand are unsupported for two inputs');
  }
  let a = emitter.ref(node.inputs[0]);
  let b = emitter.ref(node.inputs[1]);

  if (labelsA === labelsB && labelsA === outLabels) {
    emitter.line(`const ${output} = builder.mul(${a}, ${b});`);
    return;
  }

  // Labels used by only one operand and absent from the output are summed away first.
  const sumAxes = (labels: string, other: string) => [...labels].map((l, i) => (!other.includes(l) && !outLabels.includes(l) ? i : -1)).filter((i) => i >= 0);
  const keep = (labels: string, other: string) => [...labels].filter((l) => other.includes(l) || outLabels.includes(l)).join('');
  const aSum = sumAxes(labelsA, labelsB);
  const bSum = sumAxes(labelsB, labelsA);
  if (aSum.length > 0) a = chain.reduceSum(a, aSum);
  if (bSum.length > 0) b = chain.reduceSum(b, bSum);
  const la = keep(labelsA, labelsB);
  const lb = keep(labelsB, labelsA);

  const batch = [...la].filter((l) => lb.includes(l) && outLabels.includes(l));
  const contract = [...la].filter((l) => lb.includes(l) && !outLabels.includes(l));
  const aFree = [...la].filter((l) => !lb.includes(l));
  const bFree = [...lb].filter((l) => !la.includes(l));

  const sizes = (ls: string[]) => ls.map((l) => dims.get(l)!);
  const B = prod(sizes(batch));
  const M = prod(sizes(aFree));
  const K = prod(sizes(contract));
  const N = prod(sizes(bFree));

  // A → [batch, M, K], B → [batch, K, N]
  a = chain.transpose(a, [...batch, ...aFree, ...contract].map((l) => la.indexOf(l)));
  b = chain.transpose(b, [...batch, ...contract, ...bFree].map((l) => lb.indexOf(l)));
  const aTransposedShape = sizes([...batch, ...aFree, ...contract]);
  const bTransposedShape = sizes([...batch, ...contract, ...bFree]);
  a = chain.reshape(a, aTransposedShape, [B, M, K]);
  b = chain.reshape(b, bTransposedShape, [B, K, N]);

  let result = chain.next();
  emitter.line(`const ${result} = builder.matmul(${a}, ${b});`);

  const resultLabels = [...batch, ...aFree, ...bFree];
  result = chain.reshape(result, [B, M, N], sizes(resultLabels));
  result = chain.transpose(result, [...outLabels].map((l) => resultLabels.indexOf(l)));
  finish(result);
}

registerOnnxOp('Einsum', emitEinsum);
