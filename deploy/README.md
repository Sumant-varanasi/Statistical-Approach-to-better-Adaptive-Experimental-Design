# Putting the demo online

The web app (`reactor_ui.py`) has a public-demo mode, `--hosted` (or `ACOD_HOSTED=1`): every browser tab gets a
campaign of its own, dropped after an hour without a visit; at most 30 visitors are kept, two heavy computations and
two background searches run at once, requests over 2 MB are refused, and a short guided tour shows at the top of the
page. On your own machine nothing changes.

## Hugging Face Space (free, what the README links to)

The Space holds only two files; it clones this GitHub repository when it builds.

1. On [huggingface.co/new-space](https://huggingface.co/new-space): owner `Palo83`, name `reactor-advisor`,
   SDK **Docker**, template **Blank**, hardware **CPU basic (free)**, **Public**. Create.
2. In the new Space, *Files* > *Add file* > *Create a new file*: name it `Dockerfile`, paste
   [`huggingface/Dockerfile`](huggingface/Dockerfile), commit. Then open `README.md` in the Space, replace it with
   [`huggingface/README.md`](huggingface/README.md), commit.
3. The Space builds (3–5 minutes) and starts. The app is then at
   **https://palo83-reactor-advisor.hf.space** (full page) and
   **https://huggingface.co/spaces/Palo83/reactor-advisor** (inside the Hugging Face page).

Good to know:

- **New commits on GitHub** reach the Space only when it is rebuilt: *Settings* > *Factory rebuild*.
- It builds the `main` branch. To try another branch first, change `ARG BRANCH=main` in the Space's `Dockerfile`.
- **A free Space sleeps after 48 hours without visitors** and wakes on the next visit (about a minute). Open the link
  yourself the day before anyone is likely to look at it, for example before an application deadline.
- The free hardware has 2 CPUs: one piece of advice takes about 5–10 s, *Run 5 days* about a minute.
- Logs (errors only) are under the Space's *Logs* tab. `GET /healthz` answers `ok` when the server is up.

## Anywhere that runs a container

```bash
docker build -t reactor-advisor .
docker run --rm -p 7860:7860 reactor-advisor        # then open http://localhost:7860
```

The image listens on `$PORT` (default 7860), so it also runs on Render, Railway, Fly.io or Google Cloud Run. Give
it at least 1 CPU and 1 GB of memory; a host that lets a container sleep when idle is fine, the first visit then
takes longer.
