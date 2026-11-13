# TravelAgentPOC web

React 19 + TypeScript + Vite, built on Workday Canvas Kit and the Sana Canvas theme.

## Run

```sh
npm install
npm run dev      # dev server
npm run build    # tsc + vite build
npm run lint     # oxlint
```

## Layout

- `src/main.tsx`: loads Canvas tokens and the Sana theme, wraps the app in `CanvasProvider`.
- `src/App.tsx`: the screen. Currently one sample offer card.
- `src/types.ts`: hand-written mirror of the Python models in `../domain_models.py`. Keep in step by hand until generated.
- `index.html`: `data-theme="sana-canvas"` switches on the Sana theme. Remove it to fall back to the base tokens.

## Notes

- Canvas Kit docs: https://workday.github.io/canvas-kit/
- The React Compiler is not enabled.
