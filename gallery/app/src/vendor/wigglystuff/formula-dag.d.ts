import type { WidgetModel } from '../../lib/widgetModel.ts'

/** The vendored FormulaDAG front-end: an anywidget module. render() resolves to its clean-up. */
declare const widget: { render(ctx: { model: WidgetModel; el: HTMLElement }): Promise<void | (() => void)> }
export default widget
