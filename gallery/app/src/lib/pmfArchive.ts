/** Optional private study appendix. Repeated schedules share complete float64 fits without duplicating spectra. */
import { digest, validLibrary, type Library, type Plan } from './networkPmf.ts'
import { asOptions, schedule, windowProfiles, type Temporal, type WindowProfiles } from './temporalPmf.ts'

export type Archive = { digest: string; index: string; bytes: Uint8Array<ArrayBuffer> }
type Details = Omit<Exclude<Library, { error: string }>, 'profiles'>
export type ArchiveIndex = {
  input: string
  shapes: (Details & { source: string; training: string[]; rank: number })[]
  calendars: { digest: string; ids: number[] }[]
}

export async function unpackWindows(archive: Archive, plan: Plan, grid: Float64Array, input: string, batches: Temporal[]) {
  const invalid = () => Error('The window libraries do not match this study. Open a matching profiles file.')
  const { index, bytes } = archive
  if (await digest([index, bytes]) !== archive.digest) throw invalid()
  const table: ArchiveIndex = JSON.parse(index)
  if (table.input !== input || !Array.isArray(table.shapes) || !Array.isArray(table.calendars) ||
      table.calendars.length !== batches.length) throw invalid()
  let offset = bytes.byteOffset
  const n = plan.end - plan.start
  const libraries = table.shapes.map(({ rank, trials, best }) => {
    if (!Number.isInteger(rank) || rank < 1 || rank > 7 || offset + rank * n * 8 > bytes.byteOffset + bytes.length) throw invalid()
    const profiles = Array.from({ length: rank }, () => {
      const row = Array.from(new Float64Array(bytes.buffer, offset, n))
      offset += 8 * n
      return row
    })
    return { profiles, trials, best }
  })
  if (offset !== bytes.byteOffset + bytes.length) throw invalid()
  const result = new Map<string, WindowProfiles>()
  for (const t of batches) {
    const cal = schedule(plan, t.options, t.pairs)
    const ids = table.calendars.find(c => c.digest === t.digest)?.ids
    if (!Array.isArray(ids) || ids.length !== cal.tasks.length) throw invalid()
    const fits = cal.tasks.map(({ source }, i) => {
      const ref = ids[i], meta = table.shapes[ref], lib = libraries[ref]
      if (!Number.isInteger(ref) || !meta || meta.source !== source.site || meta.training.length !== source.train.length ||
        source.train.some((s, k) => s.id !== meta.training[k]) || !validLibrary(lib, plan, source, asOptions(t.options))) throw invalid()
      return lib
    })
    result.set(t.digest, windowProfiles(plan, grid, input, t.options, cal, fits))
  }
  return result
}

/** A calendar subset needs the matching trained libraries in its own schedule order. */
export function sliceWindows(pack: WindowProfiles, study: Temporal, plan: Plan, grid: Float64Array) {
  if (pack.options.first === study.options.first && pack.options.last === study.options.last) return pack
  const cal = schedule(plan, study.options, study.pairs)
  const byId = new Map(pack.fits.map(f => [JSON.stringify([f.source, f.training]), f.library]))
  const fits = cal.tasks.map(({ source }) => {
    const lib = byId.get(JSON.stringify([source.site, source.train.map(s => s.id)]))
    if (!lib) throw Error('No library for this training window.')
    return lib
  })
  return windowProfiles(plan, grid, pack.input, study.options, cal, fits)
}
