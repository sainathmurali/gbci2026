# Vercel deployment

The repository remains a static website with one retired compatibility API route. Vercel's Git integration can deploy it from the existing project.

| Setting | Value |
|---|---|
| Framework | Other / no framework |
| Root directory | repository root |
| Build command | `npm run build` |
| Output directory | `dist` |
| Node | 22 or newer |
| Install dependencies | none required |

`vercel.json` records the build command and output. `scripts/build-site.mjs` copies only the static website, publication material, poster assets and citation metadata into `dist/`. Analysis datasets and Python source are available through GitHub rather than shipped as website assets. The Python dependencies are not installed during deployment.

The paper landing page is `/`; the existing poster companion is `/poster.html`. PDF and image paths remain stable for the poster. The previously distributed author manuscript is still at `/assets/paper.pdf`; published-paper links point to `/paper/published-paper.pdf`.

The conference demo messenger exposed a client-side PIN, allowed the author flag to bypass verification, returned all threads, and used ephemeral process memory. It has been replaced with repository issue/contact links. `/api/questions` returns HTTP 410 with the issue URL. No new secret or database is needed.

Before production publication, run `npm test`, `npm run build`, and confirm the existing Vercel project's deployment branch. Connecting GitHub and Vercel permits checking the actual linked project and deployment result. A successful local build alone does not establish that the live Vercel deployment has been updated.
