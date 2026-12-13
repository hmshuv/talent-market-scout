import { Component, useEffect, useRef, type ErrorInfo, type ReactNode } from 'react'

export function Modal({
  title,
  close,
  children,
}: {
  title: string
  close: () => void
  children: React.ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return (
    <dialog ref={ref} aria-labelledby="modal-title" onCancel={close}>
      <div className="flex items-center justify-between gap-3 sticky top-0 modalhead">
        <h2 id="modal-title">{title}</h2>
        <button className="square" onClick={close} aria-label="Close dialog">
          ×
        </button>
      </div>
      {children}
    </dialog>
  )
}

export function Mark() {
  return (
    <svg aria-hidden="true" width="32" height="32" viewBox="0 0 32 32" fill="none">
      <circle cx="16" cy="16" r="14" stroke="currentColor" strokeWidth="1.6" />
      <path d="M7 21v-6m5 8V9m5 17V13m5 7v-8" stroke="currentColor" strokeWidth="2.3" />
      <path d="M17 13l9-8m-5 0h5v5" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  )
}

/** Keeps a rendering fault in one panel from blanking the workspace: the reader sees what
 * happened and how to recover, and the console keeps the stack for whoever debugs it. */
export class ErrorBoundary extends Component<
  { children: ReactNode; area: string },
  { failed: boolean }
> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Talent Market Scout could not show the ' + this.props.area, error, info)
  }
  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div role="alert" className="caution fallback">
        <strong>The {this.props.area} could not be shown.</strong>
        <p>Your search is safe. Reload the page to try again, or open a sample from the header.</p>
        <button onClick={() => location.reload()}>Reload page</button>
      </div>
    )
  }
}
