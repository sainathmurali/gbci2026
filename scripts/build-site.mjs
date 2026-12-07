import { cp, mkdir, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const output = path.join(root, "dist");
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
for (const name of ["index.html", "poster.html", "paper.css", "paper.js", "styles.css", "app.js", "assets", "paper", "CITATION.cff"]) {
  await cp(path.join(root, name), path.join(output, name), { recursive: true });
}
console.log("Built paper website and poster companion into dist/.");
