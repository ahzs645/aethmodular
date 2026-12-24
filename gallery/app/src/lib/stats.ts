export * from '@ahzs645/graph-kit/stats'
// numbers print with a true minus here (lib/format), not graph-kit's hyphen
export { fmt } from './format.ts'

/** Uncentred similarity of two nonnegative spectral shapes measured on the same channels. */
export function profileCosine(a: number[], b: number[]) {
  if (a.length !== b.length) throw Error('Profile grids differ.')
  let xy = 0, xx = 0, yy = 0
  for (let i = 0; i < a.length; i++) {
    xy += a[i] * b[i]
    xx += a[i] ** 2
    yy += b[i] ** 2
  }
  return xx && yy ? Math.min(1, xy / Math.sqrt(xx * yy)) : 0
}
