/**
 * Calendar months at Addis Ababa in two studies. Tefera et al. (2021), https://doi.org/10.3390/ijerph182111608, sampled
 * the city centre from November 2015 to November 2016: levoglucosan is read off their Figure 1a, so it is approximate,
 * and the source estimates are in their Table S2a. November is the mean of their two Novembers. Our rows are means of the
 * 245 public filters of December 2022 to March 2026: the published factors fitted to each scan, and the lignin peak
 * of woodSmoke.json.
 */
export type MonthRow = { key: string; label: string; study: '2015–16 study' | 'Our filters'; unit: string; digits: number; values: number[] }

export const addisMonths: MonthRow[] = [
  { key: 'levoglucosan', label: 'Levoglucosan', study: '2015–16 study', unit: 'ng/m³', digits: 0, values: [985, 619, 690, 660, 800, 2085, 2385, 1490, 1665, 820, 983, 800] },
  { key: 'biomass', label: 'Biomass burning', study: '2015–16 study', unit: 'µg OC/m³', digits: 1, values: [6.7, 4.2, 4.6, 4.5, 5.4, 14.2, 16.1, 10.1, 11.3, 5.6, 6.7, 5.4] },
  { key: 'vehicles', label: 'Vehicles', study: '2015–16 study', unit: 'µg OC/m³', digits: 1, values: [3.8, 4.8, 4.2, 3.7, 4.8, 10.5, 9.8, 9.0, 9.7, 5.7, 5.15, 4.0] },
  { key: 'lignin', label: 'Lignin peak', study: 'Our filters', unit: 'thousandths of absorbance', digits: 2, values: [0.62, 0.4, 0.65, 0.97, 1.63, 1.89, 1.87, 1.83, 2.6, 0.78, 0.6, 0.59] },
  { key: 'wood', label: 'Wood Burning', study: 'Our filters', unit: 'µg/m³', digits: 2, values: [0.94, 0.63, 1.33, 1.15, 0.89, 2.18, 2.0, 2.32, 1.74, 0.31, 0.45, 0.73] },
  { key: 'charcoal', label: 'Charcoal', study: 'Our filters', unit: 'µg/m³', digits: 2, values: [1.3, 1.48, 1.92, 2.54, 4.69, 3.47, 3.58, 3.37, 4.21, 1.24, 0.53, 1.25] },
  { key: 'fossil', label: 'Fossil Fuel Combustion', study: 'Our filters', unit: 'µg/m³', digits: 2, values: [1.03, 0.65, 0.59, 0.52, 0.36, 1.52, 1.15, 0.9, 1.87, 1.42, 1.72, 1.33] },
  { key: 'marine', label: 'Polluted Marine', study: 'Our filters', unit: 'µg/m³', digits: 2, values: [1.17, 1.26, 0.75, 0.41, 0.36, 0.21, 0.17, 0.19, 0.3, 0.74, 1.75, 1.34] },
  { key: 'dust', label: 'Sea Salt Mixed', study: 'Our filters', unit: 'µg/m³', digits: 2, values: [0.64, 0.95, 0.77, 0.74, 1.18, 1.53, 0.57, 0.22, 0.53, 0.24, 0.33, 0.46] },
]
/** filters of ours behind each month */
export const addisMonthFilters = [29, 28, 23, 23, 15, 21, 23, 15, 12, 9, 17, 30]
