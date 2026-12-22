import { useState } from 'react'
import { XIcon } from '@/components/Icons'

const KEY = 'aeth-gallery:intro'
const readClosed = () => { try { return localStorage.getItem(KEY) === 'closed' } catch { return false } }

/** the data's own terms: what to cite, and where the networks document it */
export function DataSources() {
  return <ul className="intro-sources">
    <li><strong>SPARTAN</strong> filters: data use and citation at <a href="https://www.spartan-network.org" target="_blank" rel="noreferrer">spartan-network.org</a>.</li>
    <li><strong>IMPROVE</strong> filters: cite Malm et al. (1994), <em>J. Geophys. Res.</em> 99, 1347–1370, and check the{' '}
      <a href="http://vista.cira.colostate.edu/IMPROVE/Data/QA_QC/Advisory.htm" target="_blank" rel="noreferrer">IMPROVE data advisories</a>.</li>
  </ul>
}

/**
 * What the gallery is, at the top of the page a visitor lands on: the question, the data, how far to trust the
 * numbers, and three places to start. Closing it is remembered in this browser; a line stays to open it again.
 */
export function GalleryIntro({ starts }: { starts: readonly { label: string; about: string; open: () => void }[] }) {
  const [closed, setClosed] = useState(readClosed)
  const set = (v: boolean) => { setClosed(v); try { if (v) localStorage.setItem(KEY, 'closed'); else localStorage.removeItem(KEY) } catch { /* the choice still holds for this visit */ } }
  if (closed) return <p className="intro-line">Work in progress; the calibration results are preliminary. <button type="button" className="link-btn" onClick={() => set(false)}>About this gallery and its data</button></p>
  return <section className="intro" aria-labelledby="gallery-intro-title">
    <div className="intro-head">
      <h2 id="gallery-intro-title">What is in this gallery</h2>
      <button type="button" className="btn quiet x-btn" aria-label="Close the introduction" onClick={() => set(true)}><XIcon /></button>
    </div>
    <p>Filter measurements of black and elemental carbon at four SPARTAN sites (Addis Ababa, Beijing, Delhi and JPL in Pasadena), with the IMPROVE network for comparison.
      The main question is why two methods, FTIR and HIPS, disagree on the same filters, most of all in Addis Ababa.</p>
    <p><strong>Work in progress.</strong> The calibration, baseline, similarity, blank and meeting pages show results that are still changing. Treat their numbers as preliminary.</p>
    {starts.length > 0 && <div className="intro-starts">
      {starts.map((s) => <button key={s.label} type="button" onClick={s.open}><strong>{s.label}</strong><span>{s.about}</span></button>)}
    </div>}
    <DataSources />
  </section>
}
