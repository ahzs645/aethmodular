import { createContext, useContext, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Dialog } from '@/components/Dialog'

/** The frame supplies one guide. Captions further down the tree can contribute their
 * live contents without detaching the figure or copying text out of the DOM. */
export const GuideSlot = createContext<HTMLDivElement | null>(null)

export function GuideDetail({ children }: { children: ReactNode }) {
  const slot = useContext(GuideSlot)
  return slot && createPortal(<div className="guide-detail">{children}</div>, slot)
}

export function ChartGuide({ name, setSlot, children, needsCaption }: {
  name: string
  needsCaption: boolean
  setSlot: (node: HTMLDivElement | null) => void
  children: ReactNode
}) {
  const [open, setOpen] = useState(false)
  const close = () => setOpen(false)
  return <>
    <button className="link-btn guide-trigger" data-caption-only={needsCaption || undefined} type="button" aria-haspopup="dialog" data-export="skip"
      onClick={() => { window.dispatchEvent(new Event('gallery:dismiss-tooltips')); setOpen(true) }}>How to read</button>
    {open && <Dialog label="How to read this chart" className="eq-dialog reading-dialog" onClose={close} initialFocus="button">
      <header><strong>How to read this chart</strong><button type="button" className="btn" onClick={close}>Close</button></header>
      <div className="eq-dialog-body">
        <strong>{name}</strong>
        {children}
        <div ref={setSlot} />
      </div>
    </Dialog>}
  </>
}
