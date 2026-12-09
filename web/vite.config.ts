import { createReadStream, existsSync, statSync } from 'node:fs';
import { resolve, normalize, sep } from 'node:path';
import type { Connect, Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

const PORT = Number(process.env.PORT ?? 5301);
const FIXTURES_DIR = resolve(import.meta.dirname, 'test/fixtures');

/**
 * Serves web/test/fixtures/* at /fixtures/* in dev and preview only, so synthetic
 * replays can be shot locally without shipping them in the public build.
 */
function serveFixtures(): Plugin {
  const handler: Connect.NextHandleFunction = (req, res, next) => {
    const url = req.url ?? '';
    if (!url.startsWith('/fixtures/')) return next();
    const rel = decodeURIComponent(url.slice('/fixtures/'.length).split('?')[0]);
    const file = normalize(resolve(FIXTURES_DIR, rel));
    if (!file.startsWith(FIXTURES_DIR + sep) || !existsSync(file) || !statSync(file).isFile()) {
      return next();
    }
    res.setHeader(
      'Content-Type',
      file.endsWith('.json') ? 'application/json' : 'application/octet-stream',
    );
    res.setHeader('Cache-Control', 'no-store');
    createReadStream(file).pipe(res);
  };
  return {
    name: 'oly-serve-fixtures',
    configureServer(server) {
      server.middlewares.use(handler);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handler);
    },
  };
}

/**
 * Share cards need absolute URLs: with SITE_URL set at build time (the public address of the
 * site, e.g. SITE_URL=https://example.org/replay/ npm run build), og:image / twitter:image
 * point at <SITE_URL>og.jpg and the page gets og:url and a canonical link.
 */
function siteMeta(): Plugin {
  const site = (process.env.SITE_URL ?? '').trim();
  return {
    name: 'oly-site-meta',
    transformIndexHtml(html) {
      if (!site) return html;
      const base = site.endsWith('/') ? site : `${site}/`;
      return html
        .replace(/(<meta (?:property="og:image"|name="twitter:image") content=")og\.jpg"/g, `$1${base}og.jpg"`)
        .replace('<meta property="og:type"', `<meta property="og:url" content="${base}" />\n    <link rel="canonical" href="${base}" />\n    <meta property="og:type"`);
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [serveFixtures(), siteMeta()],
  server: { port: PORT, strictPort: true, host: '127.0.0.1' },
  preview: { port: PORT, strictPort: true, host: '127.0.0.1' },
  build: {
    target: 'es2022',
    assetsDir: 'app',
    sourcemap: false,
    chunkSizeWarningLimit: 2500,
  },
  test: {
    include: ['src/**/*.test.ts', 'test/**/*.test.ts'],
    environment: 'node',
  },
});
