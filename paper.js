"use strict";
document.getElementById("copy-citation")?.addEventListener("click", async () => {
  const text = document.getElementById("bibtex").textContent;
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(text);
    status.textContent = "BibTeX copied.";
  } catch {
    status.textContent = "Select the citation below, or download the BibTeX file.";
  }
});
