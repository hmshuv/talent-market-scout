import { useState, type RefObject } from 'react'
import { featuredMarkets, type Sample } from './model'
import { Modal } from './shared'
import { Icon } from './WorkspaceNav'

export function SearchComposer({
  input,
  draft,
  change,
  remember,
  save,
  busy,
  refine,
  submit,
}: {
  input: RefObject<HTMLTextAreaElement | null>
  draft: string
  change: (value: string) => void
  remember: boolean
  save: (value: boolean) => void
  busy: boolean
  refine?: string
  submit: () => void
}) {
  const [filters, show] = useState(false)
  return (
    <>
      <form
        className="request-box"
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <label className={refine ? 'refine-name' : 'sr-only'} htmlFor="prompt">
          {refine ? 'Refine · ' + refine : 'Hiring request'}
        </label>
        <textarea
          id="prompt"
          name="request"
          autoComplete="off"
          rows={2}
          maxLength={800}
          required
          ref={input}
          placeholder={
            refine ? 'Try “Only remote roles”…' : 'Describe the role, location and any must-haves…'
          }
          value={draft}
          onChange={(e) => change(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              e.currentTarget.form?.requestSubmit()
            }
          }}
        />
        <div className="request-tools">
          <button type="button" disabled={busy} onClick={() => show(true)}>
            <Icon name="filter" />
            Filters
          </button>
          {!refine && (
            <label>
              <input
                type="checkbox"
                name="remember"
                checked={remember}
                onChange={(e) => save(e.target.checked)}
              />
              Remember this
            </label>
          )}
          <button
            className="send"
            disabled={busy}
            aria-label={busy ? 'Working…' : refine ? 'Run follow-up' : 'Run search'}
            aria-busy={busy}
          >
            <Icon name="send" />
          </button>
        </div>
      </form>
      {filters && (
        <Modal title="Add to your request" close={() => show(false)}>
          <p>Select a preference to add it to the search text. You can edit it before sending.</p>
          {Object.entries({
            'Work mode': ['Remote', 'Hybrid', 'On-site'],
            Experience: ['Intern', 'Junior', 'Mid-level', 'Senior', 'Lead'],
          }).map(([label, options]) => (
            <section key={label}>
              <h3>{label}</h3>
              <div className="suggestions">
                {options.map((option) => (
                  <button
                    key={option}
                    disabled={draft.length + option.length + 2 > 800}
                    onClick={() => {
                      change([draft.trim(), option].filter(Boolean).join(', '))
                      show(false)
                      requestAnimationFrame(() => input.current?.focus())
                    }}
                  >
                    {option}
                  </button>
                ))}
              </div>
            </section>
          ))}
        </Modal>
      )}
    </>
  )
}

export function Suggestions({
  items,
  choose,
  open,
  preview,
}: {
  items: Sample[]
  choose: (text: string) => void
  open: () => void
  preview: (item: Sample) => void
}) {
  return (
    <>
      <div className="suggestions">
        {['Analyst in Bangalore', 'Remote AI intern in India', 'Engineer in Texas'].map((text) => (
          <button key={text} onClick={() => choose(text)}>
            {text}
          </button>
        ))}
      </div>
      {!!items.length && (
        <section className="featured">
          <div>
            <h3>Saved briefs</h3>
            <button onClick={open}>
              View all <Icon name="right" />
            </button>
          </div>
          <div className="cities">
            {featuredMarkets(items).map(({ item, role, location, art }) => (
              <a
                key={item.id}
                href={'?sample=' + item.id}
                onClick={(e) => {
                  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
                  e.preventDefault()
                  preview(item)
                }}
              >
                <Icon name="open" />
                <div className="illustration" aria-hidden="true">
                  {['', '#dark'].map((theme) => (
                    <img
                      key={theme}
                      alt=""
                      width="556"
                      height="218"
                      src={'/' + art + '.svg' + theme}
                    />
                  ))}
                </div>
                <strong>{role}</strong>
                <span>{location}</span>
              </a>
            ))}
          </div>
        </section>
      )}
    </>
  )
}
