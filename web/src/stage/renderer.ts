// Minimal stage: WebGPURenderer (automatic WebGL2 fallback), ACES tone mapping, a key
// "sun" light with shadows that follows the action, and a hemisphere fill. Look-dev
// (postfx/, stadium kits) replaces the render function and adds to the scene.
import {
  ACESFilmicToneMapping,
  Color,
  DirectionalLight,
  Fog,
  HemisphereLight,
  PCFShadowMap,
  PerspectiveCamera,
  SRGBColorSpace,
  Scene,
  Vector3,
  WebGPURenderer,
} from 'three/webgpu';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import type { Bus } from '../core/bus';
import type { BroadcastClock } from '../core/clock';
import type { QualityTier, StageContext } from '../core/types';
import { type GpuInfo, detectTier, isMobileEnv, resolveTier } from './tier';

export interface StageOptions {
  container: HTMLElement;
  clock: BroadcastClock;
  bus: Bus;
  /** construct WebGPURenderer({ forceWebGL: true }) (fallback-path testing) */
  forceWebGL?: boolean;
  tier?: QualityTier;
}

export interface Stage extends StageContext {
  backend: GpuInfo['backend'];
  gpu: GpuInfo;
  container: HTMLElement;
  canvas: HTMLCanvasElement;
  sun: DirectionalLight;
  hemi: HemisphereLight;
  /** unit direction from the focus toward the key light (venues set it; setFocus follows it) */
  keyDir: Vector3;
  /** keeps the sun's shadow frustum on the action */
  setFocus(center: Vector3, radius: number): void;
  /** replaces the default `renderer.render(scene, camera)` (post-processing hook) */
  setRenderFn(fn: (() => void) | null): void;
  render(): void;
  resize(): void;
  dispose(): void;
}

const SUN_DIR = new Vector3(-0.45, -0.6, 0.66).normalize(); // default: from target toward the light

function readGpuInfo(renderer: WebGPURenderer): GpuInfo {
  const backend = renderer.backend as unknown as {
    isWebGPUBackend?: boolean;
    device?: { adapterInfo?: { vendor?: string; architecture?: string; device?: string; description?: string } };
    gl?: WebGL2RenderingContext;
  };
  if (backend.isWebGPUBackend) {
    const info = backend.device?.adapterInfo;
    return {
      backend: 'webgpu',
      vendor: info?.vendor,
      architecture: info?.architecture,
      device: info?.device,
      description: info?.description,
    };
  }
  let description: string | undefined;
  try {
    const gl = backend.gl;
    const ext = gl?.getExtension('WEBGL_debug_renderer_info');
    description = ext && gl ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : undefined;
  } catch {
    description = undefined;
  }
  return { backend: 'webgl2', description };
}

export async function createStage(opts: StageOptions): Promise<Stage> {
  const { container } = opts;
  const renderer = new WebGPURenderer({ antialias: false, forceWebGL: opts.forceWebGL === true });
  renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth || 1, container.clientHeight || 1);
  await renderer.init();
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  const canvas = renderer.domElement;
  canvas.classList.add('oly-canvas');
  container.appendChild(canvas);

  const gpu = readGpuInfo(renderer);
  const tier = resolveTier(detectTier(gpu, { mobile: isMobileEnv() }), gpu, opts.tier);

  const scene = new Scene();
  scene.background = new Color(0x0a0f1c);
  scene.fog = new Fog(0x0a0f1c, 60, 260);

  const camera = new PerspectiveCamera(40, (container.clientWidth || 16) / (container.clientHeight || 9), 0.08, 2600);
  camera.up.set(0, 0, 1);
  camera.position.set(-6, -8, 2.5);
  camera.lookAt(0, 0, 0.9);

  const hemi = new HemisphereLight(0xbfd4ff, 0x2a2a22, 1.1);
  hemi.position.set(0, 0, 1);
  scene.add(hemi);

  const sun = new DirectionalLight(0xfff1dc, 3.2);
  sun.castShadow = true;
  const mapSize = tier === 'ultra' ? 4096 : tier === 'high' ? 2048 : tier === 'medium' ? 2048 : 1024;
  sun.shadow.mapSize.set(mapSize, mapSize);
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = 160;
  scene.add(sun, sun.target);

  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);

  let renderFn: (() => void) | null = null;
  const focus = new Vector3();

  const stage: Stage = {
    renderer,
    scene,
    camera,
    tier,
    clock: opts.clock,
    bus: opts.bus,
    backend: gpu.backend,
    gpu,
    container,
    canvas,
    sun,
    hemi,
    keyDir: SUN_DIR.clone(),
    loadGLTF(url: string): Promise<GLTF> {
      return loader.loadAsync(url);
    },
    setFocus(center: Vector3, radius: number) {
      focus.copy(center);
      const r = Math.max(4, radius);
      sun.target.position.copy(center);
      sun.position.copy(center).addScaledVector(stage.keyDir, 60);
      const cam = sun.shadow.camera;
      if (cam.left !== -r || cam.right !== r) {
        cam.left = -r;
        cam.right = r;
        cam.top = r;
        cam.bottom = -r;
        cam.updateProjectionMatrix();
      }
      sun.target.updateMatrixWorld();
    },
    setRenderFn(fn) {
      renderFn = fn;
    },
    render() {
      if (renderFn) renderFn();
      else renderer.render(scene, camera);
    },
    resize() {
      const w = container.clientWidth || 1;
      const h = container.clientHeight || 1;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    },
    dispose() {
      renderer.setAnimationLoop(null);
      renderer.dispose();
      canvas.remove();
    },
  };
  stage.setFocus(focus, 8);
  return stage;
}
