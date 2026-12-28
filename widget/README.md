# widget

The embeddable chatbot: a ~1.4 KB (gzip) loader plus a Preact app that runs in an
iframe. Customers paste one `<script>` tag; the platform serves everything.

```
src/loader.ts    the script customers paste (budget: 8 KB gzip, enforced by `npm run size`)
src/main.tsx     the chat app inside the iframe
src/protocol.ts  the postMessage contract shared by loader and app
src/strings.ts   every user-facing string, in one file
src/safeText.ts  renders answers as DOM nodes - never innerHTML
```

Build output goes to `backend/static/widget/` (git-ignored) and is served by the API
under `/w/`. Node tooling runs in a container:

```
docker compose run --rm widget npm test      # also: lint, typecheck, build, size
```
