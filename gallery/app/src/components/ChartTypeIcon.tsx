/** Small keys for the chart directory, independent of a chart's underlying data. */
const paths:Record<string,string> = {
  'Bar chart':'M3 17V10H6V17Z M10 17V3H13V17Z M17 17V7H20V17Z',
  'Line chart':'M2 16L8 9 13 12 21 3',
  'Time series':'M2 16H21M2 12L6 10 8 4 11 14 14 8 17 10 21 4',
  'Scatter plot':'M3 14h.5 M5 10h.5 M9 12h.5 M11 7h.5 M15 10h.5 M16 5h.5 M20 3h.5',
  'Beeswarm':'M5 10h.5 M8 7h.5 M8 13h.5 M11 10h.5 M11 4h.5 M11 16h.5 M14 7h.5 M14 13h.5 M17 10h.5',
  'Box plot':'M2 6V14 M2 10H6 M6 4H16V16H6Z M10 4V16 M16 10H21 M21 6V14',
  'Violin plot':'M11 2C4 9 10 9 5 13Q2 17 11 18Q20 17 17 13C12 9 18 9 11 2Z M11 3V17',
  'Hexbin':'M5 2H10L13 6 10 10H5L2 6Z M13 6H18L21 10 18 14H13L10 10 M5 10L2 14 5 18H10L13 14',
  'Histogram':'M2 17V12H7V4H12V7H17V14H21V17Z M7 12V17 M12 7V17 M17 14V17',
  'Interval plot':'M2 5H14 M7 3V7 M9 10H21 M17 8V12 M5 15H18 M11 13V17',
  'Heatmap':'M3 2H19V18H3Z M8 2V18 M14 2V18 M3 7H19 M3 13H19 M10 9H12V11H10Z M4 15H6',
  'Correlation matrix':'M3 2H19V18H3Z M3 2L19 18 M6 10H7 M6 14H7 M11 14H12 M11 6H12 M15 6H16 M15 10H16',
  'Treemap':'M2 3H20V17H2Z M10 3V17 M10 11H20 M16 11V17',
  'Connected equations':'M2 3H9V7H2Z M14 3H21V7H14Z M5 7V10H18V7 M11 10V13 M7 13H15V17H7Z',
  'Diagram':'M2 4H9V12H2Z M9 8H17V12 M14 12H21V17H14Z',
  'Filter simulation':'M19 10A8 8 0 1 1 3 10A8 8 0 1 1 19 10Z M7 4V16 M11 3V17 M15 4V16 M4 7H18 M4 12H18',
  'Map':'M2 5L8 2 15 5 21 2V15L15 18 8 15 2 18Z M8 2V15 M15 5V18',
  'Network graph':'M4 6A2 2 0 1 1 4 2A2 2 0 1 1 4 6 M6 5L15 9 M15 11L8 15 M6 14A2 2 0 1 1 6 18A2 2 0 1 1 6 14 M18 8A2 2 0 1 1 18 12A2 2 0 1 1 18 8',
  'Radar chart':'M11 2L21 9 17 18H5L2 9Z M11 2L18 10 15 14 6 17 6 9Z',
  'Ridgeline':'M2 17Q7 17 11 12T20 17 M2 12Q5 12 8 7T20 12 M2 7Q8 7 12 3T20 7',
  'Sankey':'M2 3V17 M21 2V8 M21 14V18 M3 6C11 6 11 4 20 4 M3 9C11 9 11 7 20 7 M3 13C11 13 11 16 20 16',
  'Spectrum':'M2 16L5 15 7 6 9 13 11 10 13 16 16 2 18 16 21 13',
  'Summary':'M3 4H19 M3 10H15 M3 16H12',
  'Table':'M2 3H21V17H2Z M2 8H21 M2 13H21 M9 3V17',
  'Parallel coordinates':'M3 2V18 M11 2V18 M20 2V18 M3 4L11 14 20 9 M3 10L11 6 20 13',
  'Polar plot':'M19 10A8 8 0 1 1 3 10A8 8 0 1 1 19 10Z M11 10L17 4 M11 10L5 8 M11 10L10 17',
  'Seasonal clock':'M19 10A8 8 0 1 1 3 10A8 8 0 1 1 19 10Z M11 5V10L15 13',
  'Wind rose':'M11 10L12 2 17 5Z M11 10L4 8 6 4Z M11 10L19 12 14 18Z M11 10L9 16 4 14Z',
}

export function ChartTypeIcon({type}:{type:string}) {
  return <svg aria-hidden="true" viewBox="0 0 23 20" width="23" height="20" fill="none" stroke="currentColor"
    strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[type] ?? 'M2 3H21V17H2Z M6 10H7 M11 10H12 M16 10H17'} />
  </svg>
}
