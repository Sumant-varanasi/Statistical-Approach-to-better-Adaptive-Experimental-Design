---
title: Reactor Advisor
emoji: 🧪
colorFrom: red
colorTo: yellow
sdk: static
pinned: true
short_description: An AI that picks the next experiment for a chemical reactor
---

# Reactor Advisor: live demo

An AI that decides which experiment to run next on a catalytic fixed-bed reactor. Every real run costs a day, so
it learns the chemistry from each gas-chromatograph reading and plans the fewest runs to the most profitable
settings. Here it runs on a virtual reactor whose hidden chemistry it is never shown.

**Try it:** press **1 · Load runs and get advice**, then **2 · Run 5 days**.

It runs entirely in your browser (Python via Pyodide): nothing you type is sent anywhere. The first visit downloads
about 50 MB, usually 1–2 minutes; a desktop browser works best.

Code, results and how it was built:
[github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design](https://github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design)
