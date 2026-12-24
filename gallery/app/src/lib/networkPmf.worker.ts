import { evaluate, type Job, type TestSet } from './networkPmf'

let batch: TestSet
self.onmessage = ({ data }: MessageEvent<TestSet | Job>) => {
  if ('tests' in data) batch = data
  else self.postMessage(evaluate(data, batch))
}
