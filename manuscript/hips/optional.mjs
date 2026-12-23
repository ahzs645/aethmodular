/**
 * Material that is out of the paper and can be switched back on. Each folder in optional/ holds its text, captions,
 * figure code and data. List the ones to include in "optional" in paper.json, or for one build in HIPS_OPTIONAL.
 *
 * A section marks where the text goes: [[option:sulfate/abstract]] adds a passage, and
 * [[option:sulfate/abstract]]the paper's own words[[/option]] replaces those words.
 */
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = fileURLToPath(new URL('.', import.meta.url))
const text = (path) => readFileSync(join(HERE, path), 'utf8')
const paper = JSON.parse(text('paper.json'))
const names = readdirSync(join(HERE, 'optional')).sort()
const asked = process.env.HIPS_OPTIONAL?.split(',').map((s) => s.trim()).filter(Boolean) ?? paper.optional
for (const name of asked) if (!names.includes(name)) throw new Error(`No optional material called ${name}. There is: ${names.join(', ')}`)
export const included = names.filter((name) => asked.includes(name))

/** The figures, values, tables and estimates of the ceiling that each included folder adds. */
export const additions = await Promise.all(included.map(async (name) => (await import(`./optional/${name}/figures.mjs`)).add))
export const bibliographies = ['.', ...included.map((name) => `optional/${name}`)].map((folder) => join(HERE, folder, 'references.csl.json')).filter(existsSync)
/** The paper's figures and tables, with each optional one after the asset it names. */
export const assets = included.flatMap((name) => JSON.parse(text(`optional/${name}/assets.json`))).reduce((list, { after, ...asset }) => {
  const at = list.findIndex((a) => a.key === after)
  if (at < 0) throw new Error(`${asset.key} should follow ${after}, which is not in paper.json`)
  return list.toSpliced(at + 1, 0, asset)
}, paper.assets)

// text.md holds the passages, each under a heading with its name.
const passages = new Map(names.flatMap((name) =>
  text(`optional/${name}/text.md`).split(/^# /m).slice(1).map((part) => [`${name}/${part.slice(0, part.indexOf('\n')).trim()}`, part.slice(part.indexOf('\n')).trim()])))
const marked = [...paper.sections.map((s) => text(`sections/${s.file}`)), ...passages.values()].join('\n')
for (const key of passages.keys()) if (included.includes(key.split('/')[0]) && !marked.includes(`[[option:${key}]]`)) throw new Error(`No section has a place for [[option:${key}]]`)

export function withOptions(source, where) {
  const done = source.replace(/(\s*)\[\[option:([\w-]+\/[\w-]+)\]\](?:((?:(?!\[\[option:)[^])*?)\[\[\/option\]\])?/g, (_, gap, key, own) => {
    if (!passages.has(key)) throw new Error(`${where}: optional/ has no passage ${key}`)
    if (included.includes(key.split('/')[0])) return gap + withOptions(passages.get(key), key)
    return own === undefined ? '' : gap + own
  })
  if (done.includes('[[/option]]')) throw new Error(`${where}: a [[/option]] has no start`)
  return done
}
