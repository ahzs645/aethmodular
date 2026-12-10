import { pixelationLimit } from '@/lib/hipsPattern'
import type { TourStep } from '@/lib/pageTour'

/**
 * The guided tour of "Warren White's model and ours" (components/PageTour): its main charts in reading order, each in
 * a sentence or two taken from the chart's own title, subtitle and findings. A step whose chart is not drawn is skipped.
 */
const limit = pixelationLimit().toFixed(2)
export const WARREN_TOUR: readonly TourStep[] = [
  { target: '#wp-claims', title: 'What we can say, and how firmly',
    text: 'Each claim with what it rests on and what would overturn it. That HIPS reads low on dark filters is firm; how much, and so the Addis MAC, is not yet.' },
  { target: '#wp-picture', title: 'Why a dark filter reads low',
    text: 'The same soot spread unevenly lets light through the thin places, so HIPS sees less of it. The loss is geometry, which is why the correction goes by the filter’s darkness τ and not by its site.' },
  { target: '#wp-curves', title: 'The same kind of curve, bent further',
    text: `Both models average Beer–Lambert over an uneven deposit. Early on ours bends further than any pattern IMPROVE’s screen can make; past τ 1 it is the gentler, since Warren’s pattern runs into a wall at τ ${limit}.` },
  { target: '#wp-grid', title: 'Which α matches which τ∞',
    text: 'Every pair of Warren’s amplitude α and our ceiling τ∞, coloured by how differently they correct this site’s filters; the line is the best match for each α. Tick “Show the grid” to open it, then click a cell to redraw the page with that pair.' },
  { target: '#wp-applied', title: 'Applied to Addis',
    text: 'FTIR EC against HIPS BC, as measured and after a correction. Warren’s published α = 10, set on US cities with no Addis data, takes the −6 intercept most of the way to zero.' },
  { target: '#wp-mesh', title: 'Our screen is not IMPROVE’s',
    text: 'The Addis intercept under a screen of any hole share and amplitude. Many screens zero it, at very different MACs, so a zero intercept does not identify SPARTAN’s screen; it has to be measured.' },
  { target: '#wp-factors', title: 'Where to start correcting',
    text: `The factor each correction multiplies Fabs by, against τ. Below τ 0.45 use Fabs as reported; from there to τ ${limit} it is compromised and a corrected value carries a range; past that, shape only.` },
]
