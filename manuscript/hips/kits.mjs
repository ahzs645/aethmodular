/** Finds the built kits: GraphKit draws and fits, Document Kit writes the Word file. README.md says how to get them. */
import { existsSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const HERE = fileURLToPath(new URL('.', import.meta.url))
const FALLBACK = { GRAPH_KIT: '../../gallery/packages/graph-kit', DOCUMENT_KIT: '../../../document-kit' }
export function kit(name, entry) {
  const path = join(resolve(HERE, process.env[name] ?? FALLBACK[name]), entry)
  if (!existsSync(path)) throw new Error(`${path} is missing. Build that kit, or set ${name} to its folder.`)
  return import(pathToFileURL(path).href)
}
