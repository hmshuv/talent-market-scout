# Workspace review

The Web Interface Guidelines and Vercel React Best Practices review covered
`web/app` and the static export. These were the changes after the first complete flow.

| Area | Finding and resolution |
|---|---|
| Plan editing | The Add action wrapped at narrow widths. The control now keeps its width, and empty input receives focus. Edits are checked against recordings again before resuming. |
| Keyboard navigation | A streamed pause could appear outside the keyboard focus path. Focus moves to the question or error. Dialogs use native modal focus and Escape. Visible focus, a skip link and reduced motion support are in the stylesheet. |
| Evidence | A sentence can contain pay and skill figures. Each printed number now gets its own matching facts. Ambiguous matches are selectable. Evidence URLs are limited to HTTP and HTTPS. |
| Session recovery | Reconnecting could replay an answered pause. The client restores the conversation and resumes after the saved cursor. Stale responses cannot overwrite a newer run. |
| Rendering and requests | Catalog and saved run load in parallel. The report loads separately, and native bars avoid a charting dependency. Static output contains no server credentials. |

Recheck with `npm --prefix web run check`, `npm --prefix web test` and the Docker build.
For keyboard review, tab from the skip link through a clarification, edit a plan,
open an evidence number, dismiss with Escape and return to the composer.
Check light and dark themes at laptop width. This review is not a screen-reader
certification.
