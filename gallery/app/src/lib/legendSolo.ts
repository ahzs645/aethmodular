/**
 * A double-click on a legend item shows only that item; on the one already alone, everything again. The first click of
 * the pair has toggled the item by then (components/Legend), so an item that was alone arrives here hidden with all the
 * others. `peers` are the labels it competes with: overlays, background keys and the item's own group are left as they are.
 */
export function soloIn(hidden: ReadonlySet<string>, label: string, peers: readonly string[]): Set<string> {
  const others = peers.filter((p) => p !== label)
  const next = new Set(hidden)
  next.delete(label)
  if (!others.length) return next
  const wasAlone = hidden.has(label) && others.every((p) => hidden.has(p))
  for (const p of others) { if (wasAlone) next.delete(p); else next.add(p) }
  return next
}
