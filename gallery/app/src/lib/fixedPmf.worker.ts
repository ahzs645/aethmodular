import { identifyRun, projectPack } from './fixedPmf'

self.onmessage = async ({ data }: MessageEvent<ArrayBuffer>) => {
  try {
    const run = await identifyRun(projectPack(data))
    self.postMessage({ run }, { transfer: [data] })
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : 'Invalid PMF bundle' })
  }
}
