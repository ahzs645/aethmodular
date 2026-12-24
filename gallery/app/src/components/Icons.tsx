/** The header's small line icons (16 px, currentColor). */
const Svg = ({ children }: { children: React.ReactNode }) => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>{children}</svg>
)
export const SearchIcon = () => <Svg><circle cx="7" cy="7" r="4.5" /><path d="m10.4 10.4 3.6 3.6" /></Svg>
export const BookIcon = () => <Svg><path d="M2.5 3.2C4.3 2.4 6.2 2.5 8 3.6c1.8-1.1 3.7-1.2 5.5-.4v9.6c-1.8-.8-3.7-.7-5.5.4-1.8-1.1-3.7-1.2-5.5-.4z" /><path d="M8 3.6v9.6" /></Svg>
/** a chart's add-to-section button, and the same once it is in */
export const PlusIcon = () => <Svg><path d="M8 3v10M3 8h10" /></Svg>
export const CheckIcon = () => <Svg><path d="M3 8.5l3.2 3.2L13 4.8" /></Svg>
/** custom sections: cards stacked on a page */
export const SectionsIcon = () => <Svg><path d="M2.5 3h11v4.5h-11zM2.5 10h4.5v3.5h-4.5zM9 10h4.5v3.5H9z" /></Svg>
export const ViewsIcon = () => <Svg><path d="M4.5 2.5h7v11l-3.5-2.6-3.5 2.6z" /></Svg>
/** close and remove: a drawn ×, centred in its square button (styles.css .x-btn) where a typed one sits on the text baseline */
export const XIcon = () => <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" /></svg>
/** put back, undo: a drawn ↺, in the same square button as XIcon (styles.css .x-btn) */
export const UndoIcon = () => <svg width="13" height="13" viewBox="0 0 13 13" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M3.2 4.4A4.3 4.3 0 1 1 2.4 8" /><path d="M2.6 1.8v2.8h2.8" /></svg>
export const SidebarIcon = () => <Svg><rect x="2" y="2.5" width="12" height="11" rx="1.5" /><path d="M10 2.5v11" /></Svg>
/** one chart framed, with the arrows to the next and previous */
/** the Dashboard: a page of tiles */
export const DashboardIcon = () => <Svg><rect x="2" y="2" width="5" height="6" rx="1" /><rect x="9" y="2" width="5" height="3.5" rx="1" /><rect x="2" y="10" width="5" height="4" rx="1" /><rect x="9" y="7.5" width="5" height="6.5" rx="1" /></Svg>
export const SingleChartIcon = () => <Svg><rect x="4" y="3" width="8" height="10" rx="1.2" /><path d="M2 6.2.8 8 2 9.8M14 6.2 15.2 8 14 9.8" /></Svg>
export const TextSizeIcon = () => <Svg><path d="M2 12.5 5 4l3 8.5M3.1 9.5h3.8" /><path d="M9.5 12.5 11.6 7l2.1 5.5M10.2 10.7h2.8" /></Svg>
/** open a panel larger (arrows out to the corners) */
export const ExpandIcon = () => <Svg><path d="M9.5 2.5h4v4M13.5 2.5 9 7M6.5 13.5h-4v-4M2.5 13.5 7 9" /></Svg>
export const CollapseIcon = () => <Svg><path d="M9 3v4h4M9 7l4.5-4.5M7 13V9H3M7 9l-4.5 4.5" /></Svg>
export const PencilIcon = () => <Svg><path d="M10.8 2.7a1.5 1.5 0 0 1 2.1 0l.4.4a1.5 1.5 0 0 1 0 2.1L6 12.5l-3.2.7.7-3.2z" /><path d="m9.6 3.9 2.5 2.5" /></Svg>
export const ExplainIcon = () => <Svg><circle cx="8" cy="8" r="6" /><path d="M8 7.2v4" /><path d="M8 4.8v.01" /></Svg>
/** light theme (a sun), dark theme (a moon), auto (half and half: follows the system) */
export const SunIcon = () => <Svg><circle cx="8" cy="8" r="2.8" /><path d="M8 1.8v1.4M8 12.8v1.4M1.8 8h1.4M12.8 8h1.4M3.6 3.6l1 1M11.4 11.4l1 1M3.6 12.4l1-1M11.4 4.6l1-1" /></Svg>
export const MoonIcon = () => <Svg><path d="M13 9.6A5.5 5.5 0 0 1 6.4 3a5.5 5.5 0 1 0 6.6 6.6z" /></Svg>
export const AutoThemeIcon = () => <Svg><circle cx="8" cy="8" r="5.5" /><path d="M8 2.5v11a5.5 5.5 0 0 0 0-11z" fill="currentColor" /></Svg>
