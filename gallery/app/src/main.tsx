import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { isEmbed, isEmbedChart, restoreSharedView, watchSharedViews } from './lib/views'
import { watchEmbedChart } from './lib/embedChart'
import { installUndo } from './lib/undo'
import { watchScrollDirection } from './lib/scrollDirection'
import { watchScrollEdges } from './lib/scrollEdges'
import { installPageScrollbar } from './lib/overlayScroll'
import { upgradeExperimentalLink } from './experiments'
import { upgradePmfLink } from './lib/pmfLinks'
import './lib/colorTheme'
import './lib/themeCss'
import './styles.css'
import './experiments.css'

// an iframe embed shows the charts only (no header, no filter panel)
if (isEmbed()) document.documentElement.dataset.embed = '1'
if (isEmbedChart()) watchEmbedChart()

// an old #tab=experimental link opens the page's new topic area (experiments/index.ts); before App reads the hash
upgradeExperimentalLink()
window.addEventListener('hashchange', upgradeExperimentalLink)
watchSharedViews()
watchScrollDirection()
watchScrollEdges()
// the page's scrollbar floats over the content (lib/overlayScroll)
installPageScrollbar()
// a shared `#v=<token>` link is expanded into the plain URL the app reads before it renders
restoreSharedView().finally(() => {
  // an old PMF link's settings under the keys the charts read now; first in line, so it runs before they do
  upgradePmfLink()
  window.addEventListener('popstate', upgradePmfLink)
  // ⌘Z / Ctrl+Z over every setting in the URL, from the view the link opened on
  installUndo()
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  )
})
