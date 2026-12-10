import type { SectionPageProps } from '../../types'
import { AddisStudyBenchmarks, AddisStudyReadiness } from '../study/Context'
import { AddisStudyTimeline } from '../study/Timeline'
import { AddisStudySeasons } from '../study/Seasonal'
import { AddisStudyDiurnal } from '../study/Diurnal'
import { AddisStudyEvents } from '../study/Events'
import { AddisStudyHistoricalFits, AddisStudyLoadingSensitivity, AddisStudyOpticalSensitivity, AddisStudySourceMaterials } from '../study/Methods'

/** Published study context and the saved local record, with a fixed study population. */
export function AddisStudy({ meta, onPage }: SectionPageProps) {
  return <>
    <AddisStudyBenchmarks />
    <AddisStudyTimeline meta={meta} />
    <AddisStudySeasons meta={meta} />
    <AddisStudyDiurnal meta={meta} />
    <AddisStudyEvents meta={meta} />
    <AddisStudySourceMaterials onPage={onPage} />
    <AddisStudyOpticalSensitivity />
    <AddisStudyLoadingSensitivity />
    <AddisStudyHistoricalFits />
    <AddisStudyReadiness />
  </>
}
