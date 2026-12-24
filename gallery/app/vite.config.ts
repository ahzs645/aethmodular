import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath, URL } from 'node:url'
import { defineConfig, loadEnv, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const fingerprint = () => {
  const hash = createHash('sha256')
  const visit = (dir: string) => { for (const f of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) { const path = `${dir}/${f.name}`; if (f.isDirectory()) visit(path); else { hash.update(path); hash.update(readFileSync(path)) } } }
  visit('src'); visit('../packages/graph-kit/src'); hash.update(readFileSync('package-lock.json')); return hash.digest('hex')
}

const src = (p: string) => fileURLToPath(new URL(`./src/${p}`, import.meta.url))

/**
 * VITE_PUBLIC_BUILD=1 (the GitHub Pages deploy, build_share.py) leaves out every section that
 * src/sections/sections.json marks private ("public": false): its import resolves to src/sections/omitted.ts,
 * so none of its code is compiled. An "unlisted" section is compiled (App hides it from the menu). Any other
 * build includes every section.
 */
function omittedSections(mode: string): string[] {
  if (loadEnv(mode, process.cwd(), 'VITE_').VITE_PUBLIC_BUILD !== '1' && process.env.VITE_PUBLIC_BUILD !== '1') return []
  const manifest = JSON.parse(readFileSync(src('sections/sections.json'), 'utf8')) as { sections: Record<string, { public: boolean | 'unlisted' }> }
  return Object.entries(manifest.sections).filter(([, s]) => !s.public).map(([key]) => key)
}

/** the commit being built; outside a git checkout (an unpacked archive) the CI's GITHUB_SHA, else "unknown", instead of a crash */
function sourceRevision(): string {
  try {
    return execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim()
  } catch {
    return process.env.GITHUB_SHA ?? 'unknown'
  }
}

// This opt-in route only exists on the loopback dev server. Never bake the path or scans into dist.
function localPmf(file: string): Plugin {
  return {
    name: 'local-pmf',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/__local-pmf', (req, res) => {
        if (req.method !== 'GET' || req.socket.remoteAddress !== '127.0.0.1' ||
            req.headers.host !== '127.0.0.1:' + req.socket.localPort ||
            req.headers['sec-fetch-site'] !== 'same-origin' || req.headers['x-gallery-pmf'] !== '1') {
          res.writeHead(403).end()
          return
        }
        res.setHeader('Cache-Control', 'no-store')
        res.setHeader('Content-Type', 'application/octet-stream')
        createReadStream(file).on('error', () => res.headersSent ? res.destroy() : res.writeHead(404).end()).pipe(res)
      })
    },
  }
}

export default defineConfig(({ mode, command }) => {
  const omitted = omittedSections(mode)
  if (omitted.length) console.log(`public build: leaving out section(s) ${omitted.join(', ')}`)
  const local = command === 'serve' && !omitted.length && process.env.AETHMODULAR_PMF_FILE
  return {
    plugins: [react(), ...(local ? [localPmf(local)] : [])],
    define: { __LOCAL_PMF__: Boolean(local), 'import.meta.env.VITE_SOURCE_REVISION': JSON.stringify(sourceRevision()), 'import.meta.env.VITE_SOURCE_FINGERPRINT': JSON.stringify(fingerprint()) },
    resolve: {
      alias: [
        ...omitted.map((key) => ({ find: new RegExp(`^@/sections/${key}$`), replacement: src('sections/omitted.ts') })),
        { find: '@', replacement: src('') },
      ],
      // the toolkit is linked from gallery/packages/geo-toolkit, whose own node_modules hold dev copies
      // of these: one React and one MapLibre for the whole page
      dedupe: ['d3', 'react', 'react-dom', 'maplibre-gl'],
    },
    server: { port: 5178, open: !local, ...(local ? { host: '127.0.0.1', cors: false } : {}) },
    // the source-only visibility check reads the bundle alone, so it skips copying the data
    build: { outDir: 'dist', copyPublicDir: process.env.GALLERY_BUNDLE_ONLY !== '1' },
  }
})
