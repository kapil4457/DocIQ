# DocuSama Frontend

Next.js 16 (App Router) client for DocuSama: chat with your organization's documents,
manage workspaces and members, and administer AI credit budgets.

> **Architecture overview with diagrams** (system components, RAG pipeline, model
> gateway, credits, guardrails): see the [root README](../README.md).
> **Backend API reference**: [`../backend/README.md`](../backend/README.md).

> ⚠️ This Next version has breaking changes vs training data — see `AGENTS.md`
> (the block is re-added by `next dev`; keep it committed).

## Getting started

```bash
npm install
npm run dev     # development server
npm run build && npm run lint
```

`NEXT_PUBLIC_API_URL` points at the backend (default `http://localhost:8000`).

## Structure

```
frontend/
├── app/                     # App Router pages
│   ├── chat/                # conversation UI (SSE streaming, step timeline)
│   ├── workspaces/          # workspace list + management
│   ├── global-documents/    # org-wide documents
│   ├── my-organization/     # member management + AI credits admin
│   │   └── ai-credits/      # org super admin: allocations + spend by category
│   ├── settings/            # personal MCP config + AI credit balance card
│   └── login/               # authentication
├── components/
│   ├── ui/                  # design-system primitives (buttons, dialogs, toasts,
│   │                        #   rate-limit + credits-exhausted banners)
│   ├── stats/               # consumption + AI-spend charts (SVG, validated palettes)
│   ├── chat/                # chat surface components
│   └── documents/           # upload + review flows
└── lib/                     # api client (auth refresh, 429/402 handling),
                             #   chat SSE parser, ai-credits client, rate-limit events
```

## Resilient UX contract

The frontend surfaces backend policies rather than hiding them:

- **429 rate limits** → a global countdown banner derived from the backend's
  `Retry-After` header (both `apiFetch` and the SSE stream path detect it).
- **402 credit exhaustion** → a persistent banner pointing the member at their
  org admin; the org admin page shows who's over budget and what each category
  (ingestion vs response) cost.
- **401** → silent token refresh, then logout if refresh fails.
- All errors carry the backend's structured `{error, detail}` shape.

## AI credits UI

- **Member** (Settings): budget, spent (split ingestion/response), remaining —
  with a monthly stacked spend chart.
- **Org super admin** (My Organization → AI credits): per-member monthly budgets
  in dollars, per-member usage by category for the period, org monthly spend
  stacked by member, and the per-member allocation audit trail
  (who changed what, when, and from what value).
