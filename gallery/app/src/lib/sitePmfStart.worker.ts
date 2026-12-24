import { fitShapes, type FitTask } from './sitePmf'

self.onmessage = ({ data }: MessageEvent<FitTask>) => {
  try {
    const { x, se, rank, huber, seed, cap } = data
    const result = fitShapes(x, se, rank, huber, seed, step => {
      if (step % 100 === 0) self.postMessage({ step })
    }, cap)
    self.postMessage({ result })
  } catch (e) {
    self.postMessage({ error: e instanceof Error ? e.message : 'Fit failed.' })
  }
}
