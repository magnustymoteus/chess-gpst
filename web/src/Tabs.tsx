import type { Tab } from './overlay'

const TABS: { id: Tab; label: string; disabled?: string }[] = [
  { id: 'neurons', label: 'Neurons' },
  { id: 'attention', label: 'Attention' },
  { id: 'lens', label: 'Logit lens' },
  { id: 'probe', label: 'Board probe', disabled: 'not available yet: needs trained probes' },
]

export function Tabs({ tab, onTab }: { tab: Tab; onTab: (t: Tab) => void }) {
  return (
    <div className="tabs">
      {TABS.map((t) => (
        <button
          key={t.id}
          className={t.id === tab ? 'tab on' : 'tab'}
          disabled={!!t.disabled}
          title={t.disabled}
          onClick={() => onTab(t.id)}
        >
          {t.label}
        </button>
      ))}
    </div>
  )
}
