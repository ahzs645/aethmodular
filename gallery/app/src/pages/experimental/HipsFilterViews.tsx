import { useEffect, useRef, useState } from 'react'
import { Segmented } from '@/components/ChartFrame'
import { Dialog } from '@/components/Dialog'
import { fmt } from '@/lib/format'
import { depositFor, depositTypes, fieldWidth, P, sampleAir, sampling, area, screens, type Deposit, type DepositKind, type Screen } from '@/lib/hipsPaper'
import { clumpedDeposit, omega, screenLight, WHITE_ALPHA } from '@/lib/hipsPattern'
import improvePhoto from '@/assets/improve-white-2023.jpg'
import csnPhoto from '@/assets/csn-ptfe-epa-2022.jpg'
import spartanPhoto from '@/assets/spartan-bibu-0017-1.jpg'

export const screenTypes = Object.keys(screens) as Screen[]
export const shade = (t: number) => 'rgb(' + [249,251,247].map(v => Math.round(v*t)).join(',') + ')'
const side = 640
const grains = 320
let texture: number[] | undefined

// Schematic on the same physical scale for every screen. The backing is absent
// when HIPS reads a filter. Only the load above each region affects the shade.
function paintScreen(ctx: CanvasRenderingContext2D, screen: Screen, detail: boolean, h: number, opening: number, support: number, exposed: number, mask = false) {
  const square = screen === 'SPARTAN'
  const dx = side * screens[screen].pitch / fieldWidth(detail,exposed)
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
function paintClumps(ctx: CanvasRenderingContext2D, screen: Screen, detail: boolean, h: number, alpha: number, L: number, exposed: number) {
  const z = texture ??= clumpedDeposit(P, grains*grains)
  paintScreen(ctx,screen,detail,h,alpha === 1 ? 0 : 1,0,exposed,true)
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
type Sample = { volume: number; ideal: number; exposed: number }
function Disc({ screen, detail, deposit, L, exposed = area }: View & { exposed?: number; deposit: Deposit; L: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { alpha, h, clumps } = typeof deposit === 'string'
    ? { alpha:1, h:0, clumps:deposit === 'Clumped' } : deposit
  useEffect(()=>{
    // The clump model reads the mask back. Keep rasterisation consistent across zooms.
    const ctx = canvas.current?.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    const draw = () => {
      if (clumps) return paintClumps(ctx,screen,detail,h,alpha,L,exposed)
      const { opening, support } = screenLight(L,alpha,h)
      paintScreen(ctx,screen,detail,h,opening,support,exposed)
    }
    draw()
    if (detail || alpha === 1 || screen === 'SPARTAN') return
    const observer = new ResizeObserver(draw)
    observer.observe(ctx.canvas)
    return () => observer.disconnect()
  },[L,alpha,h,clumps,screen,detail,exposed])
  return <canvas className="hp-disc" ref={canvas} width={side} height={side} aria-hidden="true" />
}

export function Filter({ volume, ideal, deposit, ...view }: View & Sample & { deposit: Deposit }) {
  const { L, reported, tau, transmission } = sampleAir(ideal, volume, deposit, view.exposed)
  return <div className="hp-filter">
    <b>{fmt(volume, 2)} m³</b>
    <Disc {...view} deposit={deposit} L={L} />
    <span>τ {fmt(tau,3)}</span>
    <strong>{fmt(reported,1)} <small>Mm⁻¹</small></strong>
    <span>{fmt(100*transmission,1)} % transmitted</span>
  </div>
}

// Original JPEGs from the linked sources. The circular thumbnails use pixel
// coordinates on each photograph. The crops have no common physical calibration.
const whiteSlides = 'https://improvevisibility.org/docs/IMPROVE%20Steering%20Committee%20Meetings/Fall%202023_Kalispell%20MT/06-HIPS-Update-White.pdf'
const photos = {
  IMPROVE: {
    src:improvePhoto, width:842, height:817, cx:422, cy:415, diameter:720,
    title:'IMPROVE · PTFE deposit', credit:'White (2023)',
    alt:'A dark circular deposit with staggered dots across the surface of a white IMPROVE filter.',
    note:<>The lighter spaces between the dots follow the filter support. White’s <a href={whiteSlides+'#page=4'}>three close-ups on slide 4</a> show how the pattern varies with absorptance. The screen model uses an estimated 0.39 mm pitch.</>,
    source:<a href={whiteSlides+'#page=1'}>Warren H. White, IMPROVE Steering Committee, 2023, slide 1</a>,
  },
  CSN: {
    src:csnPhoto, width:299, height:277, cx:149, cy:130, diameter:218,
    title:'CSN · 47 mm PTFE filter', credit:'US EPA (2022)',
    alt:'CSN PTFE filter in a clear dish with an identifier near the edge of the membrane.',
    note:<>The EPA presentation identifies this as the 47 mm PTFE filter used in the Met One SASS or SuperSASS. The photograph shows the filter type. It cannot resolve the roughly 0.20 mm spacing. The standard CSN exposed area is 11.86 cm². Equal conditions use 3.53 cm².</>,
    source:<a href="https://www.epa.gov/system/files/documents/2022-10/beaver_melinda_2.pdf#page=3">Melinda Beaver and Doug Jager, US EPA, CSN Updates and Overview, 2022, slide 3</a>,
  },
  SPARTAN: {
    src:spartanPhoto, width:1417, height:944, cx:631.4, cy:501.2, diameter:130,
    title:'SPARTAN · BIBU-0017-1', credit:'Oxford et al. (2026)',
    alt:'SPARTAN filter from Bujumbura with a square grid across the deposit on a calibrated background.',
    note:<>The grid on this Bujumbura filter repeats about every 9.5 pixels across a deposit about 130 pixels wide. This gives roughly 1.5–1.6 mm between lines for a 19.9–21.2 mm deposit. The spacing in Addis Ababa remains unverified.</>,
    source:<><a href="https://doi.org/10.5194/amt-19-7933-2026-supplement">Oxford et al. (2026), Fig. S7</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></>,
  },
} satisfies Record<Screen, unknown>

function Photo({ screen, detail }: View) {
  const [open,setOpen] = useState(false)
  const photo = photos[screen]
  const { width, height, cx, cy, diameter } = photo
  return <>
    <button type="button" className="hp-specimen" aria-label={'View '+screen+' photo'} aria-haspopup="dialog" onClick={()=>setOpen(true)}>
      <span className="hp-photo">
        <img alt="" src={photo.src} style={{
          width:100*width/diameter*(detail ? 5 : 1)+'%',
          transform:'translate(-'+100*cx/width+'%, -'+100*cy/height+'%)',
        }} />
      </span>
      <b>View photo</b><span>{photo.credit}</span>
    </button>
    {open && <Dialog label={screen+' filter photograph'} className="eq-dialog hp-photo-dialog" onClose={()=>setOpen(false)}>
      <header><strong>{photo.title}</strong><button type="button" className="btn quiet" onClick={()=>setOpen(false)}>Close</button></header>
      <div className="eq-dialog-body">
        <img alt={photo.alt} src={photo.src}/>
        <p>{photo.note}</p>
        <p>{photo.source}. The comparison uses a circular crop of this photograph.</p>
      </div>
    </Dialog>}
  </>
}

export function FilterExamples({screen, detail, volume, actual, exposed, ideal, kind, alpha, h, setScreen, setKind, show, setShow}: View & Sample & {
  actual:boolean; show:string; setShow:(value:string)=>void; kind:DepositKind; alpha:number; h:number; setScreen:(s: Screen)=>void; setKind:(k: DepositKind)=>void
}) {
  const sizes = show === 'Screen sizes'
  return <div className="hp-examples">
    <div className="hp-options">
      <Segmented label="Compare" value={show} onChange={setShow} options={['Screen sizes','Deposits']} />
      <span className="control">{detail ? '5× detail' : 'Whole filter · 1×'} · {sizes ? 'Models' : screen} · {fmt(fieldWidth(detail,sizes ? area : exposed),1)} mm across</span>
    </div>
    {sizes ? <>
      <div className="hp-references">
        {screenTypes.map(s=>{
          const { pitch, open } = screens[s]
          return <div className="hp-reference" key={s}>
            <h3>{s}</h3>
            <button type="button" className="hp-specimen" onClick={()=>{setScreen(s);setKind('Warren mesh')}}
              aria-pressed={screen === s && kind === 'Warren mesh' && alpha === sampling(s,actual).alpha && h === open/100}
              aria-label={'Use '+s+' mesh preset'}>
              <Disc screen={s} detail={detail} deposit={{alpha:WHITE_ALPHA,h:open/100}} L={1} />
              <b>Model · {detail ? '5×' : '1×'}</b>
              <span>≈{fmt(pitch,2)} mm pitch · {fmt(fieldWidth(detail)/pitch,detail || s === 'SPARTAN' ? 1 : 0)} across</span>
            </button>
            <Photo screen={s} detail={detail} />
          </div>
        })}
      </div>
      <p className="hp-small">
        {detail ? 'At 5× you see the central fifth of each image’s width. ' : 'Use 5× zoom to see the fine spacing in the IMPROVE and CSN models. '}
        These spacing diagrams always use the same field of view, L = 1 and α = {WHITE_ALPHA}. The photos have different scales, and the CSN mesh is too fine to see in the EPA photo. Select a photo for the full image and source.
      </p>
    </> : <>
      <div className="hp-examples-grid">
        {depositTypes.map(k=>{
          const deposit = depositFor(k,alpha,h)
          const sample = sampleAir(ideal,volume,deposit,exposed)
          return <button key={k} type="button" className="hp-specimen" onClick={()=>setKind(k)} aria-label={'Use '+k+' deposit'} aria-pressed={kind===k}>
            <Disc {...{screen,detail,deposit,exposed}} L={sample.L} />
            <b>{k}</b><span>{fmt(sample.reported,1)} Mm⁻¹</span>
          </button>
        })}
      </div>
      <p className="hp-small">All four diagrams use the second sample ({fmt(volume,2)} m³). At α = 1, Warren mesh gives the uniform reading, and Mesh + clumps gives the clumped reading. The combined pattern is a hypothesis.</p>
    </>}
  </div>
}
