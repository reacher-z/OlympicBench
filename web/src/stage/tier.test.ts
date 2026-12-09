import { describe, expect, it } from 'vitest';
import { detectTier, resolveTier, tierAtLeast, tierFromURL } from './tier';

describe('quality tiers', () => {
  it('detects by backend and adapter', () => {
    expect(detectTier({ backend: 'webgl2' }, { mobile: false })).toBe('medium');
    expect(detectTier({ backend: 'webgpu', vendor: 'amd', architecture: 'rdna-2' }, { mobile: false })).toBe('high');
    expect(detectTier({ backend: 'webgpu', vendor: 'nvidia', architecture: 'ada' }, { mobile: false })).toBe('ultra');
    expect(detectTier({ backend: 'webgpu', vendor: 'apple', description: 'Apple M3 Max' }, { mobile: false })).toBe('ultra');
    expect(detectTier({ backend: 'webgpu', vendor: 'google', architecture: 'swiftshader' }, { mobile: false })).toBe('low');
    expect(detectTier({ backend: 'webgpu', vendor: 'nvidia' }, { mobile: true })).toBe('low');
    // software rasterisers on the WebGL2 fallback (headless Chrome, GPU-less VMs)
    expect(detectTier({ backend: 'webgl2', description: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)' }, { mobile: false })).toBe('low');
    expect(detectTier({ backend: 'webgl2', description: 'llvmpipe (LLVM 17.0.6, 256 bits)' }, { mobile: false })).toBe('low');
    expect(detectTier({ backend: 'webgl2', description: 'ANGLE (Intel, Mesa Intel(R) UHD Graphics 620, OpenGL 4.6)' }, { mobile: false })).toBe('medium');
  });

  it('caps WebGL2 at medium and honours overrides', () => {
    expect(resolveTier('high', { backend: 'webgpu' }, 'ultra')).toBe('ultra');
    expect(resolveTier('medium', { backend: 'webgl2' }, 'ultra')).toBe('medium');
    expect(resolveTier('medium', { backend: 'webgl2' }, 'low')).toBe('low');
    expect(tierAtLeast('high', 'medium')).toBe(true);
    expect(tierAtLeast('low', 'medium')).toBe(false);
  });

  it('reads the URL override from hash or query', () => {
    expect(tierFromURL({ hash: '#e=x&tier=low', search: '' })).toBe('low');
    expect(tierFromURL({ hash: '', search: '?tier=ultra' })).toBe('ultra');
    expect(tierFromURL({ hash: '#tier=bogus', search: '' })).toBeUndefined();
  });
});
