// The shape of a TSL node graph: node types in traversal order plus the values of the constants
// baked into it. Two materials with the same shape generate the same WGSL, so three compiles one
// GPU program and one render pipeline for both; a per-object number written as a constant
// (instead of a uniform) gives each object its own program. Used by tests to keep material
// families on one program.
type AnyNode = {
  id?: number;
  type?: string;
  nodeType?: string | null;
  isConstNode?: boolean;
  isUniformNode?: boolean;
  value?: unknown;
  _getChildren?: (ignores: Set<unknown>) => Iterable<{ property: string; childNode: AnyNode }>;
};

function constValue(v: unknown): string {
  if (v === null || v === undefined) return String(v);
  if (typeof v === 'number' || typeof v === 'boolean') return String(+Number(v).toPrecision(6));
  const o = v as { toArray?: () => number[]; isColor?: boolean; r?: number; g?: number; b?: number };
  if (o.isColor) return `rgb(${[o.r, o.g, o.b].map((x) => +Number(x).toPrecision(6)).join(',')})`;
  if (typeof o.toArray === 'function') return `[${o.toArray().map((x) => +Number(x).toPrecision(6)).join(',')}]`;
  return typeof v;
}

export function shaderShape(root: unknown): string {
  const out: string[] = [];
  const seen = new Map<AnyNode, number>();
  const walk = (n: AnyNode, via: string) => {
    if (!n || typeof n !== 'object') return;
    const prior = seen.get(n);
    if (prior !== undefined) {
      out.push(`${via}=@${prior}`);
      return;
    }
    seen.set(n, seen.size);
    const kind = n.type ?? 'Node';
    if (n.isConstNode) out.push(`${via}=${kind}:${n.nodeType}(${constValue(n.value)})`);
    else if (n.isUniformNode) out.push(`${via}=${kind}:${n.nodeType}`);
    else out.push(`${via}=${kind}`);
    if (typeof n._getChildren !== 'function') return;
    for (const { property, childNode } of n._getChildren(new Set())) walk(childNode, property);
  };
  walk(root as AnyNode, 'root');
  return out.join(' ');
}
