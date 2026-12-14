/**
 * A minimal stand-in for an anywidget model, so a widget's front-end (an ESM `render({ model, el })`, e.g. the
 * vendored FormulaDAG) runs inside the gallery with no notebook kernel behind it. Trait values live in a plain
 * object; set() notifies `change:<name>` listeners at once, as a Backbone model does in the browser. What a Python
 * observer would do on the kernel side is an `on('change:…')` listener here (components/FormulaGraph computes each
 * formula's value that way). save_changes() and send() have no kernel to reach, so they only notify `save`/`send`.
 */

type Listener = (...args: unknown[]) => void

export interface WidgetModel {
  get(name: string): any
  set(name: string, value: unknown): void
  setMany(patch: Record<string, unknown>): void
  on(event: string, cb: Listener): void
  off(event?: string | null, cb?: Listener | null): void
  save_changes(): void
  send(content: unknown, callbacks?: unknown, buffers?: unknown[]): void
}

export function createWidgetModel(initial: Record<string, unknown>): WidgetModel {
  const state: Record<string, unknown> = { ...initial }
  const listeners = new Map<string, Listener[]>()
  const fire = (event: string, ...args: unknown[]) => (listeners.get(event) ?? []).slice().forEach((cb) => cb(...args))
  const events = (spec: string) => spec.split(/\s+/).filter(Boolean)
  return {
    get: (name) => state[name],
    set(name, value) {
      if (Object.is(state[name], value)) return
      state[name] = value
      fire(`change:${name}`, value)
      fire('change')
    },
    setMany(patch) {
      // Publish related traits together. A layout listener needs the new routes and
      // their matching rows in the same redraw, even when both traits changed.
      const pending = new Map<Listener, unknown>()
      let changed = false
      for (const [key, value] of Object.entries(patch)) {
        if (Object.is(state[key], value)) continue
        changed = true
        state[key] = value
        for (const cb of listeners.get(`change:${key}`) ?? []) pending.set(cb, value)
      }
      for (const [cb, value] of pending) cb(value)
      if (changed) fire('change')
    },
    on(spec, cb) { for (const e of events(spec)) listeners.set(e, [...(listeners.get(e) ?? []), cb]) },
    off(spec, cb) {
      if (!spec) { listeners.clear(); return }
      for (const e of events(spec)) listeners.set(e, cb ? (listeners.get(e) ?? []).filter((f) => f !== cb) : [])
    },
    save_changes: () => fire('save'),
    send: (content) => fire('send', content),
  }
}
