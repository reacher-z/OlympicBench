// Pipeline prewarm. WebGPU compiles a render pipeline the first time a material is drawn, and
// the GPU process stalls the frame until it is ready, so every director cut to unseen props
// used to hitch. renderer.compileAsync only covers what the initial camera sees, and only for
// the canvas target, not the post pipeline's MRT scene pass or the shadow pass. Instead, one
// frame goes through the real render path with frustum culling off and every hidden drawable
// shown, which compiles the main, shadow and reflection pipelines of the whole scene at once.
import { AddEquation, AdditiveBlending, CustomBlending, DoubleSide, type Material, type Object3D, OneFactor } from 'three/webgpu';

const DRAWABLE = (o: Object3D & { isMesh?: boolean; isSprite?: boolean; isPoints?: boolean; isLine?: boolean }) =>
  o.isMesh === true || o.isSprite === true || o.isPoints === true || o.isLine === true;

const isLight = (o: Object3D) => (o as { isLight?: boolean }).isLight === true;

/**
 * Renders once with everything drawable in view, then restores visibility and culling.
 * The set of lights in the frame stays exactly what it is: it is part of every render
 * object's cache key, so a prewarm frame with more lights (e.g. spots inside a hidden rig
 * that is shown for its meshes) compiles pipelines the replay never uses, and three rebuilds
 * each object the first time it is drawn for real. Returns how many objects were changed.
 */
export function prewarmScene(root: Object3D, render: () => void): number {
  const culled: Object3D[] = [];
  const hidden: Object3D[] = [];
  const darkened: Object3D[] = [];
  // lights that are off now, by their own flag or a hidden ancestor
  const off: Object3D[] = [];
  const collect = (o: Object3D, parentOn: boolean) => {
    const on = parentOn && o.visible;
    if (!on && isLight(o)) off.push(o);
    for (const c of o.children) collect(c, on);
  };
  collect(root, true);
  root.traverse((o) => {
    if (isLight(o)) return;
    if (!o.visible && (DRAWABLE(o) || o.children.length > 0)) {
      hidden.push(o);
      o.visible = true;
    }
    if (DRAWABLE(o) && o.frustumCulled) {
      culled.push(o);
      o.frustumCulled = false;
    }
  });
  for (const l of off) {
    if (!l.visible) continue;
    l.visible = false;
    darkened.push(l);
  }
  try {
    render();
  } finally {
    for (const o of hidden) o.visible = false;
    for (const o of culled) o.frustumCulled = true;
    for (const l of darkened) l.visible = true;
  }
  return hidden.length + culled.length + darkened.length;
}

/**
 * Starts a new node frame on a WebGPU renderer. three's scene pass (PassNode) draws once per
 * node frame id and only the animation loop advances the id, so a second render in the same
 * task just recomposites the first one's image. Each prewarm render calls this first so it
 * draws the scene again with its own material swaps.
 */
export function freshFrame(renderer: unknown): void {
  (renderer as { _nodes?: { nodeFrame?: { update?: () => void } } } | null)?._nodes?.nodeFrame?.update?.();
}

/**
 * Resolves once the GPU has finished all work submitted so far (true), or after `timeoutMs`
 * (false); false at once on a backend without a WebGPU queue. After a prewarm the GPU process
 * still compiles every pipeline it was handed (hundreds per scene; seconds on a warm shader
 * cache, up to a minute on a cold one), and nothing is presented until it is done.
 */
export function gpuIdle(renderer: unknown, timeoutMs = 90_000): Promise<boolean> {
  const queue = (renderer as { backend?: { device?: { queue?: { onSubmittedWorkDone?: () => Promise<void> } } } } | null)?.backend?.device
    ?.queue;
  if (!queue?.onSubmittedWorkDone) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => resolve(false), timeoutMs);
    queue.onSubmittedWorkDone!().then(
      () => {
        clearTimeout(timer);
        resolve(true);
      },
      () => {
        clearTimeout(timer);
        resolve(false);
      },
    );
  });
}

/** One/One-style blending: the destination is kept whole and the source added, so draw order is irrelevant. */
function isAdditive(m: Material): boolean {
  if (m.blending === AdditiveBlending) return true;
  return m.blending === CustomBlending && m.blendDst === OneFactor && m.blendEquation === AddEquation;
}

/**
 * Makes every transparent, double-sided, additive material that writes no depth draw in a
 * single pass. three draws a transparent double-sided material twice (back faces, then front
 * faces) so normal blending composites in order, which gives it two pipelines in every render
 * context it appears in (main pass, reflections, environment capture). Additive light (beams,
 * glows, shafts, sparks) sums the same in any order, so one pass draws the identical image.
 * Returns how many materials it changed.
 */
export function singlePassAdditive(root: Object3D): number {
  let n = 0;
  root.traverse((o) => {
    const mat = (o as { material?: Material | Material[] }).material;
    if (!mat) return;
    for (const m of Array.isArray(mat) ? mat : [mat]) {
      if (!m || m.forceSinglePass || !m.transparent || m.side !== DoubleSide || m.depthWrite || !isAdditive(m)) continue;
      m.forceSinglePass = true;
      n++;
    }
  });
  return n;
}
