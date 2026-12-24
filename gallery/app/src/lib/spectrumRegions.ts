import { bandKey, type SpectralInterval } from './spectra.ts'

export interface CustomRegion extends SpectralInterval {
  custom: true
  label: string
  fill: string
  visible: boolean
}
export interface RegionSettings { regions: CustomRegion[]; builtins: boolean }

// Keep share links independent of this browser's storage. Read only the
// expected values, in particular never accept arbitrary SVG paint strings.
export function encodeRegions({ regions, builtins }: RegionSettings) {
  return regions.length ? JSON.stringify([builtins, ...regions.map(r => [r.label.trim(), r.hi, r.lo, r.fill, r.visible])]) : ''
}

export function regionError(rows: CustomRegion[]) {
  const names = new Set<string>(), intervals = new Set<string>()
  for (const row of rows) {
    const name = row.label.trim().toLowerCase()
    if (!name || name.length > 40) return 'Give each region a name of up to 40 characters.'
    if (names.has(name)) return 'Choose a different name for each region.'
    if (!Number.isFinite(row.hi) || !Number.isFinite(row.lo) || row.hi > 4000 || row.lo < 500 || row.hi <= row.lo)
      return 'The high limit must exceed the low limit. Use 500–4000 cm⁻¹.'
    if (intervals.has(bandKey(row))) return 'Two regions have the same limits.'
    names.add(name)
    intervals.add(bandKey(row))
  }
  return null
}

export function decodeRegions(value: string): RegionSettings {
  const empty = { builtins: true, regions: [] }
  if (!value) return empty
  try {
    const [builtins, ...rows] = JSON.parse(value)
    if (typeof builtins !== 'boolean' || !rows.length) return empty
    const regions: CustomRegion[] = []
    for (const row of rows) {
      if (!Array.isArray(row)) return empty
      const [label, hi, lo, fill, visible] = row
      if (typeof label !== 'string' || typeof visible !== 'boolean' || typeof fill !== 'string' || !/^#[0-9a-f]{6}$/i.test(fill)) return empty
      regions.push({ label, hi, lo, fill, visible, custom: true })
    }
    return regionError(regions) ? empty : { builtins, regions }
  } catch { return empty }
}
