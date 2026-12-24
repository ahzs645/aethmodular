import { createContext, useContext, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Dialog } from '@/components/Dialog'

/** The frame supplies one guide. Captions further down the tree can contribute their
 * live contents without detaching the figure or copying text out of the DOM. */
export const GuideSlot = createContext<HTMLDivElement | null>(null)

export function GuideDetail({ children }: { children: ReactNode }) {
  const slot = useContext(GuideSlot)
  return slot && createPortal(<div className="guide-detail">{children}</div>, slot)
}

export function ChartGuide({ name, setSlot, children, needsCaption, trigger = 'How to read', heading = 'How to read this chart' }: {
  name?: string
  trigger?: string
  heading?: string
  needsCaption?: boolean
  setSlot?: (node: HTMLDivElement | null) => void
  children: ReactNode
}) {
  const triggerRef = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const close = () => setOpen(false)
  return <>
    <button ref={triggerRef} className="link-btn guide-trigger" data-caption-only={needsCaption || undefined} type="button" aria-haspopup="dialog" data-export="skip"
      onClick={() => { window.dispatchEvent(new Event('gallery:dismiss-tooltips')); setOpen(true) }}>{trigger}</button>
    {open && <Dialog portalTarget={triggerRef.current?.closest('dialog')} label={heading} className="eq-dialog reading-dialog" onClose={close} initialFocus="button">
      <header><strong>{heading}</strong><button type="button" className="btn" onClick={close}>Close</button></header>
      <div className="eq-dialog-body">
        {name && <strong>{name}</strong>}
        {children}
        {setSlot && <div ref={setSlot} />}
      </div>
    </Dialog>}
  </>
}
