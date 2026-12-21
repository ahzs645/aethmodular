import type { Region } from '@ahzs645/graph-kit/react/SpectralRegions'
import { SPECTRAL_REGION } from '@/lib/theme'
export * from '@ahzs645/graph-kit/react/SpectralRegions'

export const ANALOG_SELECTION_EXCLUDED: Region[] = [SPECTRAL_REGION.co2, SPECTRAL_REGION.aboveCH]
// the fill is read when drawn, so it follows the theme (lib/theme setInkTheme changes SPECTRAL_REGION in place)
const hatched = (r: Region): Region => ({ lo: r.lo, hi: r.hi, label: r.label, hatch: true, get fill() { return r.fill } })
export const OCT1_ALSO_EXCLUDED: Region[] = [hatched(SPECTRAL_REGION.ptfe), hatched(SPECTRAL_REGION.belowOct1)]
