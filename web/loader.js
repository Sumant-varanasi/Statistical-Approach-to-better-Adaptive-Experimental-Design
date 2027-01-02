/* Reactor Advisor, browser version: loads the page from wherever this script came from.

   A page anywhere (the Hugging Face Space, GitHub Pages, web/index.html on your own machine) needs only
     <script src=".../web/loader.js"></script>
   This fetches ui/index.html from the same place, points its style sheet and script there, adds web/browser.js
   (which runs the Python side in this browser) in front of ui/app.js, and shows the page. */
(function () {
  "use strict";
  const BASE = new URL("../", document.currentScript.src).href;          // the repository root
  const note = document.createElement("p");
  note.style.cssText = "font:16px system-ui,-apple-system,'Segoe UI',sans-serif;margin:3rem;color:#1d2433";
  note.textContent = "Loading Reactor Advisor…";
  document.body.appendChild(note);
  fetch(BASE + "ui/index.html")
    .then((r) => {
      if (!r.ok) throw new Error(`ui/index.html: HTTP ${r.status}`);
      return r.text();
    })
    .then((html) => {
      html = html
        .replace(/(href|src)="(app\.(?:css|js)[^"]*)"/g, (m, attr, file) => `${attr}="${BASE}ui/${file}"`)
        .replace(/<script src="[^"]*app\.js[^"]*"><\/script>/,
                 (tag) => `<script src="${BASE}web/browser.js" data-base="${BASE}"></script>\n${tag}`);
      document.open();
      document.write(html);
      document.close();
    })
    .catch((e) => {
      note.textContent = "Could not load Reactor Advisor: " + e.message;
    });
})();
