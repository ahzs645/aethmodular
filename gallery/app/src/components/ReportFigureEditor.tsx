import { useState } from 'react'
import { ChartEditor } from '@ahzs645/graph-kit/react/ChartEditor'
import { Dialog } from './Dialog'
import type { FigureSpec } from './Figure'
import type { Row, Value } from '@/lib/table'
import { reportFigure } from '@/lib/reportFigure'

/** Freeze the selected rows at opening. The underlying chart retains its own filters and fits. */
export default function ReportFigureEditor({spec, rows, color, close}: {
  spec: FigureSpec; rows: Row[]; color: (key: Value) => string; close: () => void
}) {
  const [copy] = useState(() => {
    try { return { chart: reportFigure(spec, rows, color) } }
    catch (error) { return { error: String(error) } }
  })
  return <Dialog label="Edit report figure" className="export-dialog" style={{ width:'min(840px,94vw)',maxHeight:'90dvh',overflow:'auto' }} onClose={close}>
    <header><strong>Edit report figure</strong><button type="button" className="btn" onClick={close}>Close</button></header>
    {copy.chart ? <>
      <p>Report copy of the selected data. Download Chart JSON to reopen edits. The gallery keeps its original controls, fits and overlays.</p>
      <ChartEditor initial={copy.chart} fileName="gallery-figure"
        writePdf={async pages => (await import('@/lib/export')).renderPdfPages(pages.map(({svg})=>({title:'',svg})))}
      />
    </> : <p role="alert">{copy.error} Narrow the selection or use the original figure export.</p>}
  </Dialog>
}
