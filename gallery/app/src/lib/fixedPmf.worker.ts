import { projectPack } from './fixedPmf'

self.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
  try {
    const run = projectPack(data)
    self.postMessage({ run }, { transfer: [data] })
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : 'Invalid PMF bundle' })
  }
}
