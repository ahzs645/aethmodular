import { useState } from 'react'
import { DataTable } from '@/components/DataTable'
import { Dialog } from '@/components/Dialog'
import { ViewsPanel } from '@/components/ViewsMenu'
import { useFixedPmf } from '@/lib/fixedPmfSession'
import { auditFits } from '@/lib/fixedPmf'
import { pct } from '@/lib/format'

const studies = [
  { code: 'ETAD', site: 'Addis Ababa', author: 'Anwar · 2025', url: 'https://escholarship.org/uc/item/0nm8n2xr',
    kind: 'SPARTAN FTIR', use: 'The gallery uses five shapes recovered from the archive. The original blank list is uncertain.' },
  { code: 'ZAPR', site: 'Pretoria', author: 'Anwar et al. · 2026', url: 'https://doi.org/10.1007/s44408-026-00172-9',
    kind: 'SPARTAN FTIR', use: 'Seven factors grouped into two classes. Obtain the numerical profiles, 13 blank spectra or their errors, and mass conversions to test transfer.' },
  { code: 'USPA', site: 'Pasadena', author: 'Guzman-Morales et al. · 2014', url: 'https://doi.org/10.1016/j.atmosenv.2013.08.047',
    kind: 'CalNex FTIR', use: 'Inspect the C–H region for differences from this separate campaign. Check filter substrate and baseline processing before comparing amplitudes.' },
  { code: 'INDH', site: 'Delhi', author: 'Bhandari et al. · 2020', url: 'https://acp.copernicus.org/articles/20/735/2020/',
    kind: 'Delhi Aerosol Supersite', use: 'Compare seasonal patterns. The mass spectrometer measured ions, so its factors cannot be applied to an infrared scan.' },
  { code: 'CHTS', site: 'Beijing', author: 'Tong et al. · 2021', url: 'https://acp.copernicus.org/articles/21/9859/2021/',
    kind: 'Winter mass spectra', use: 'Check winter haze and combustion hypotheses. The two mass spectrometers use different channels from FTIR.' },
  { code: 'BDDU', site: 'Dhaka', author: 'Liu et al. · 2024', url: 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11020157/',
    kind: 'SPARTAN elements', use: 'Check matched elements such as zinc and lead. This elemental analysis supplies context for sources.' },
  { code: 'ETBI', site: 'Bishoftu', author: 'Station record', url: 'https://www.spartan-network.org/bishoftu-ethiopia',
    kind: 'SPARTAN site', use: 'A transfer test for the Addis model. A local numerical FTIR model remains unverified.' },
]

export function ProfileLibrary({ onSites }: { onSites?: (codes: string[]) => void }) {
  const { run, codes, setExpected, expected } = useFixedPmf()
  const [panel, setPanel] = useState<'library' | 'save' | null>(null)
  const close = () => setPanel(null)
  const samples = panel === 'library' && run ? [...run.byId.values()] : []
  const prepared = (code: string) => auditFits(samples.filter(s => !s.ref &&
    (code === '*' ? !s.id.startsWith('ETAD-') : s.id.startsWith(code + '-'))), 0, run?.weights[0].limit ?? 0)
  const rate = (code: string) => {
    const { count, n, rate } = prepared(code)
    return n ? count + '/' + n + ' · ' + pct(rate, 1) : '—'
  }
  const mismatch = run && expected && run.version !== expected
  return <>
    <button className="btn" onClick={() => setPanel('library')}>Profile library &amp; papers</button>
    {run && <button className="btn" onClick={() => { setExpected(run.version); setPanel('save') }}>Save or restore view</button>}
    {mismatch && <span role="alert">Model differs from the saved view. Check the bundle before comparing results.</span>}
    {panel && <Dialog label={panel === 'save' ? 'PMF views' : 'Profile library'} className="export-dialog" onClose={close}
      style={{ width: panel === 'save' ? 'min(430px, 100%)' : 'min(980px, 100%)' }}>
      <header><strong>{panel === 'save' ? 'PMF views' : 'Profile library and research'}</strong>
        <button className="btn" onClick={close}>Close</button></header>
      {panel === 'save' ? <>
        <p className="chart-note">Save settings, model ID and the current selection in this browser. Open the matching private bundle again in a new session. Shared links can include filter IDs.</p>
        <ViewsPanel onClose={close} savedOnly />
      </> : <>
        <p><strong>Addis Ababa · five recovered profiles</strong> · {run ? 'Model ' + (run.version.slice(0, 12) || 'ID unavailable') : 'Open a private bundle to score filters'}</p>
        {run && <p className="chart-note">{run.grid.length} channels · {samples.length} scans · {samples.filter(s => s.ref).length} reference scans in file · Reference {pct(run.weights[0].limit, 2)} · {run.alternative} {pct(run.weights[1].limit, 2)}</p>}
        <p className="chart-note">Select a site to explore the Addis fit there. These rates use the complete prepared file, excluding reference filters, with the reference weights and limit. The gallery’s Samples filters apply only after opening a site.</p>
        <DataTable rows={studies} rowKey={s => s.code} columns={[
          { key: 'site', label: 'Site', value: s => onSites && codes.includes(s.code) ?
            <button className="btn" onClick={() => { onSites([s.code]); close() }}>{s.site}</button> : s.site },
          { key: 'rate', label: 'Within limit', num: true, value: s => rate(s.code) },
          { key: 'source', label: 'Evidence', value: s => <><a href={s.url} target="_blank" rel="noopener noreferrer">{s.author}</a><br />{s.kind}</> },
          { key: 'use', label: 'How to use the evidence', value: s => s.use },
        ]} />
        {run && <p><strong>All sites outside Addis</strong> · {rate('*')}</p>}
        <p className="chart-note">Network comparisons · <a href="https://gmd.copernicus.org/articles/18/6767/2025/" target="_blank" rel="noopener noreferrer">Fine dust at 25 SPARTAN sites</a> · <a href="https://doi.org/10.1021/acs.est.8b01658" target="_blank" rel="noopener noreferrer">Global source modelling</a>. Use these to check regional patterns, keeping the measurement methods separate.</p>
        <p className="chart-note">Only compatible five-profile Addis bundles can be scored here. Before adding a site model, verify the wavenumber grid, baseline correction, uncertainty weights, factor order and mass scale. Test it on independent local filters and compare with source tracers.</p>
      </>}
    </Dialog>}
  </>
}
