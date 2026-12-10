# Review UI

React/TypeScript/Vite frontend for hybrid clusters, attention, historical graphs,
and separately labeled baseline outcomes.

```bash
pnpm install --frozen-lockfile
pnpm dev
```

The API is expected at `http://127.0.0.1:8000`. Set `DEEPCASE_API_TARGET` when starting
Vite to override its proxy. `pnpm build` checks TypeScript and produces `dist/`.
For static hosting, configure a same-origin `/api/*` route to the API; Vite's
local proxy is not part of the production build. No model code runs in the browser.

The initial screen shows Experiment 1 training history and development results.
The API's `DEEPCASE_REVIEW_MODE=exp1` configuration hides the hybrid and later-event
tabs. See [application workflow](../docs/application-workflow.md) for setup.
