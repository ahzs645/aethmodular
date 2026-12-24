// One extra channel sees pattern 1 again. Changing its SE should move only that amplitude.
export function fixture({ id = 'TEST-0001-1', x = [1, -1, 0, 0, 2, 3], se = 2, duplicate = false, volume = 2, training = false, dated = false, monthly = false } = {}) {
  const sample = { id, date: '2023-02-01', ref: false, start: 0, n: 6, volume }
  const weights = [.5, .6].map(limit => ({ limit, blanks: ['ETAD-9000-7', 'ETAD-9001-7'] }))
  const samples = duplicate ? [sample, { ...sample, id: 'TEST-0001-2' }] : [sample]
  if (training) for (let i = 0; i < 15; i++) {
    samples.push({ ...sample, ...(dated ? { date: monthly ? new Date(Date.UTC(2022, i + 6, 1)).toISOString().slice(0, 10) : '2023-03-' + String(i + 1).padStart(2, '0') } : {}), id: 'ZAPR-' + String(i).padStart(4, '0') + '-1' })
  }
  const header = new TextEncoder().encode(JSON.stringify({
    schema: 'aeth-fixed-pmf/1', channels: 6, k: [3, 1, 1, 1, 2], weights, samples,
  }))
  const offset = Math.ceil((4 + header.length) / 8) * 8
  const profiles = Array.from({ length: 5 }, (_, i) => [0, 1, 2, 3, 4, 0].map(j => Number(i === j)))
  const values = [[1590, 1591, 1592, 1593, 1594, 1595], ...profiles, [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, se], ...samples.map((_, i) => training && i ? [.2, i % 3 + .1, .4, .15, i / 3, i / 4] : x)].flat()
  const bytes = new ArrayBuffer(offset + 8 * values.length)
  new DataView(bytes).setUint32(0, header.length, true)
  new Uint8Array(bytes, 4, header.length).set(header)
  new Float64Array(bytes, offset).set(values)
  return bytes
}
