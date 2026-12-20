// Classify the renderer inside each chart, not incidental nouns in its caption.
// Multiple encodings may share a frame. A new renderer stays browsable in Other.
const rules = [
  ['Heatmap', /weathercorrelations|heatmap|heatmatrix|comparisonmatrix|heatcell|sitemonthmatrix|heatgrid|heat2d|tilematrix/i],
  ['Correlation matrix', /correlogram|correlationmatrix/i],
  ['Scatter plot', /scatter|crossplot|splitfit|parityplot|splitcheck|washoutpanel|stationpanel|moisturepoints|siteoncurve|networkoncurve|sitemultiples|pilotposition|whereitsits/i],
  ['Hexbin', /hexbin/i],
  ['Histogram', /histogram/i],
  ['Box plot', /boxplot|boxwhisker|distributionpanel/i],
  ['Violin plot', /violin|distributionpanel/i],
  ['Beeswarm', /beeswarm|distributionpanel/i],
  ['Ridgeline', /ridgeline/i],
  ['Bar chart', /stackedbars|barrows|barplot|barchart|selectionranking|cohortcomposition|spartansites|sitekeepchart|monthlyclimate|^(bars|bar|correlationranking|siterank|networkrankplacement|functionalgroups)$/i],
  ['Line chart', /correctioncurve|ruleresponse|sweep(plot)?$|linechart|curveplot|lineplot|responseplot|monthlyband|timeseries|trendplot/i],
  ['Time series', /timeseries|timeline|monthlyclimate|monthlyband|pmfcoverage|stackedpanels|stripseries|dateplot/i],
  ['Interval plot', /interval|forest|coefficientplot|effectplot|dumbbell/i],
  ['Spectrum', /spectrum|spectra(lplot|traces?|view)?$/i],
  ['Map', /geomap|bubblemap|compositionmap|^map$|sitemap|maplibre/i],
  ['Treemap', /treemap/i],
  ['Sankey', /sankey/i],
  ['Network graph', /speciesgraph|networkgraph|nodegraph/i],
  ['Parallel coordinates', /parallelcoordinates/i],
  ['Radar chart', /radar/i],
  ['Wind rose', /windrose|pollutionrose/i],
  ['Seasonal clock', /seasonalclock/i],
  ['Table', /table$|^table$|pairedmetrics/i],
  ['Connected equations', /formulagraph|curveequations|airEquations/i],
  ['Filter simulation', /^FilterExamples$|^Picture$/],
  ['Polar plot', /polarplot/i],
  ['Diagram', /derivation|schematic|apparatus|FlowDiagram/i],
  ['Summary', /^(Findings|NoteTile|StatTile|SiteCards|SiteSummary|Conclusion|NextSteps|CloseoutStart|FullRangeVibesStatus)$/],
]
export function visualTypes(tags) {
  const types = rules.filter(([,re])=>tags.some(t=>re.test(t))).map(([type])=>type)
  return types.length ? types : ['Other figures']
}
