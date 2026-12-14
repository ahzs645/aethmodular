import { useEffect, useRef, useState } from 'react'
import { Segmented } from '@/components/ChartFrame'
import { Dialog } from '@/components/Dialog'
import { fmt } from '@/lib/format'
import { depositFor, depositTypes, fieldWidth, P, sampleAir, screens, type Deposit, type DepositKind, type Screen } from '@/lib/hipsPaper'
import { clumpedDeposit, omega, screenLight, WHITE_ALPHA } from '@/lib/hipsPattern'
import specimen from '@/assets/spartan-bibu-0017-1.jpg'

export const screenTypes = Object.keys(screens) as Screen[]
export const shade = (t: number) => 'rgb(' + [249,251,247].map(v => Math.round(v*t)).join(',') + ')'
const side = 640
const grains = 320
let texture: number[] | undefined

// Schematic on the same physical scale for every screen. The backing is absent
// when HIPS reads a filter. Only the load above each region affects the shade.
function paintScreen(ctx: CanvasRenderingContext2D, screen: Screen, detail: boolean, h: number, opening: number, support: number, mask = false) {
  const square = screen === 'SPARTAN'
  const dx = side * screens[screen].pitch / fieldWidth(detail)
  const dy = square ? dx : dx*Math.sqrt(3)/2
  const radius = Math.sqrt(h*dx*dy/Math.PI)
  const width = dx*Math.sqrt(h)
  // Fade unresolved rows into the area-weighted mean. Sampling them
  // directly below two device pixels per row produces false moiré bands.
  const rows = side/dy
  const pixels = ctx.canvas.clientWidth * window.devicePixelRatio / rows
  const resolved = Math.min(1,Math.max(0,(pixels-2)/2))
  const mean = h*opening+(1-h)*support
  const color = (t:number) => {
    const light = mean + resolved*(t-mean)
    return mask ? 'rgb(' + Math.round(light*255) + ',0,0)' : shade(light)
  }
  ctx.fillStyle = color(support)
  ctx.fillRect(0,0,side,side)
  if (opening === support || resolved === 0) return
  ctx.save()
  ctx.translate(side/2,side/2)
  // Approximate orientation of the Bujumbura photograph. Rotation has no effect on tau.
  if (square) ctx.rotate(Math.PI/6)
  ctx.fillStyle = color(opening)
  ctx.beginPath()
  const span = square ? side*.72 : side/2
  for (let row = -Math.ceil(span/dy); row <= Math.ceil(span/dy); row++) {
    const y = row*dy, offset = !square && row % 2 ? dx/2 : 0
    for (let x = -Math.ceil(span/dx+1)*dx + offset; x < span+dx; x += dx) {
      if (square) ctx.rect(x-width/2,y-width/2,width,width)
      else {
        ctx.moveTo(x+radius,y)
        ctx.arc(x,y,radius,0,2*Math.PI)
      }
    }
  }
  ctx.fill()
  ctx.restore()
}

// Draw the same seeded clumps in every example. The 5× view covers the central
// fifth in both dimensions. The model reports the full analytical expectation.
function paintClumps(ctx: CanvasRenderingContext2D, screen: Screen, detail: boolean, h: number, alpha: number, L: number) {
  const z = texture ??= clumpedDeposit(P, grains*grains)
  paintScreen(ctx,screen,detail,h,alpha === 1 ? 0 : 1,0,true)
  const image = ctx.getImageData(0,0,side,side)
  const d = image.data, base = L/omega(alpha,h)
  const thin = z.map(t=>Math.exp(-base*t))
  const thick = alpha === 1 ? thin : z.map(t=>Math.exp(-base*alpha*t))
  const span = detail ? grains/5 : grains
  const index = Array.from({length:side},(_,i)=>(grains-span)/2+Math.floor(i*span/side))
  for (let y=0,k=0;y<side;y++) for (let x=0;x<side;x++,k+=4) {
    const i = index[y]*grains+index[x]
    const t = thin[i] + d[k]/255*(thick[i]-thin[i])
    d[k] = 249*t
    d[k+1] = 251*t
    d[k+2] = 247*t
  }
  ctx.putImageData(image,0,0)
}

type View = { screen: Screen; detail: boolean }
type Sample = { volume: number; ideal: number }
function Disc({ screen, detail, deposit, L }: View & { deposit: Deposit; L: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { alpha, h, clumps } = typeof deposit === 'string'
    ? { alpha:1, h:0, clumps:deposit === 'Clumped' } : deposit
  useEffect(()=>{
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    const draw = () => {
      if (clumps) return paintClumps(ctx,screen,detail,h,alpha,L)
      const { opening, support } = screenLight(L,alpha,h)
      paintScreen(ctx,screen,detail,h,opening,support)
    }
    draw()
    if (detail || alpha === 1 || screen === 'SPARTAN') return
    const observer = new ResizeObserver(draw)
    observer.observe(ctx.canvas)
    return () => observer.disconnect()
  },[L,alpha,h,clumps,screen,detail])
  return <canvas className="hp-disc" ref={canvas} width={side} height={side} aria-hidden="true" />
}

export function Filter({ volume, ideal, deposit, ...view }: View & Sample & { deposit: Deposit }) {
  const { L, reported, tau, transmission } = sampleAir(ideal, volume, deposit)
  return <div className="hp-filter">
    <b>{fmt(volume, 2)} m³</b>
    <Disc {...view} deposit={deposit} L={L} />
    <span>τ {fmt(tau,3)}</span>
    <strong>{fmt(reported,1)} <small>Mm⁻¹</small></strong>
    <span>{fmt(100*transmission,1)}% transmitted</span>
  </div>
}

// Unmodified 1417 × 944 JPEG embedded in Oxford et al. (2026), supplement
// p. 12, Fig. S7, CC BY 4.0. The viewport is centred on the deposit at
// (631.4,501.2) px. Its diameter is ~130 px. No synthetic detail is added.
function Photo({ showField }: { showField:boolean }) {
  const [open,setOpen] = useState(false)
  return <>
    <button type="button" className="hp-specimen" aria-haspopup="dialog" onClick={()=>setOpen(true)}>
      <span className="hp-photo">
        <img alt="" src={specimen} style={{width:100*1417/130+'%'}} />
        {showField && <span className="hp-photo-field" aria-hidden="true" />}
      </span>
      <b>SPARTAN photo</b>
      <span>Whole deposit · View photo</span>
    </button>
    {open && <Dialog label="Bujumbura filter photograph" className="eq-dialog hp-photo-dialog" onClose={()=>setOpen(false)}>
      <header><strong>SPARTAN · BIBU-0017-1</strong><button type="button" className="btn quiet" onClick={()=>setOpen(false)}>Close</button></header>
      <div className="eq-dialog-body">
        <img alt="SPARTAN filter with a square grid visible across the deposit on the calibrated background used in the study" src={specimen}/>
        <p>The filter in this photograph comes from Bujumbura, Burundi. The grid repeats about every 9.5 pixels across a deposit about 130 pixels wide. This corresponds to roughly 1.5–1.6 mm between lines for a 19.9–21.2 mm deposit. The thumbnail keeps the whole deposit in view. When you magnify the SPARTAN samples, the ring marks the area shown at 5×.</p>
        <p>Photograph from <a href="https://doi.org/10.5194/amt-19-7933-2026-supplement">Oxford et al. (2026), Fig. S7</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. The comparison shows a circular crop. This is the full published image.</p>
      </div>
    </Dialog>}
  </>
}

export function FilterExamples({screen, detail, volume, ideal, kind, alpha, h, setScreen, setKind, show, setShow}: View & Sample & {
  show:string; setShow:(value:string)=>void; kind: DepositKind; alpha:number; h:number; setScreen:(s: Screen)=>void; setKind:(k: DepositKind)=>void
}) {
  const sizes = show === 'Screen sizes'
  const scaleLabel = sizes ? (detail ? 'IMPROVE & CSN' : 'All models') : screen
  const showField = screen === 'SPARTAN' && detail
  return <div className="hp-examples">
    <div className="hp-options">
      <Segmented label="Compare" value={show} onChange={setShow} options={['Screen sizes','Deposits']} />
      <span className="control">{scaleLabel} · {detail ? '5× detail' : 'Whole filter'} · {fmt(fieldWidth(detail),1)} mm across</span>
    </div>
    <div className="hp-examples-grid">
      {sizes ? <>
        {screenTypes.map(s=>{
          // Keep the SPARTAN reference at the same scale as the photograph.
          const magnified = s !== 'SPARTAN' && detail
          const { pitch, open } = screens[s]
          const across = fieldWidth(magnified) / pitch
          return <button key={s} type="button" className="hp-specimen" onClick={()=>{setScreen(s);setKind('Warren mesh')}}
            aria-pressed={screen === s && kind === 'Warren mesh' && alpha === WHITE_ALPHA && h === open/100}
            aria-label={'Use '+s+' mesh preset'}>
            <Disc screen={s} detail={magnified} deposit={{alpha:WHITE_ALPHA,h:open/100}} L={1} />
            <b>{s} · {magnified ? '5×' : '1×'}</b>
            <span>≈{fmt(pitch,2)} mm pitch · {fmt(across,magnified || s === 'SPARTAN' ? 1 : 0)} across</span>
          </button>
        })}
        <Photo showField={showField} />
      </> : depositTypes.map(k=>{
        const deposit = depositFor(k,alpha,h)
        const sample = sampleAir(ideal,volume,deposit)
        return <button key={k} type="button" className="hp-specimen" onClick={()=>setKind(k)} aria-label={'Use '+k+' deposit'} aria-pressed={kind===k}>
          <Disc {...{screen,detail,deposit}} L={sample.L} />
          <b>{k}</b><span>{fmt(sample.reported,1)} Mm⁻¹</span>
        </button>
      })}
    </div>
    {sizes ? <p className="hp-small">
      {detail ? 'Choose Whole filter to compare spacing at the same scale. ' : 'Fine dots can merge at this scale. Choose 5× detail to see them. '}
      {showField && 'The ring marks the part of the SPARTAN deposit shown in the two samples above. '}
      Pitch is the distance between neighboring openings. The models use L = 1 and α = {WHITE_ALPHA}. Actual CSN deposits can be nearly uniform. The <a href="https://doi.org/10.5194/amt-19-7933-2026-supplement">Oxford et al. photo, Fig. S7</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, cropped) shows reflected light from one Bujumbura filter. Use it to compare spacing only.
    </p> :
      <p className="hp-small">All four diagrams use the second sample ({fmt(volume,2)} m³). At α = 1, Warren mesh gives the uniform reading, and Mesh + clumps gives the clumped reading. The combined pattern is a hypothesis.</p>}
  </div>
}
