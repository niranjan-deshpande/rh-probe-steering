# Class talk: Haufe-transforming probes into steering vectors

8–10 minute presentation of the paper (13 slides).

- `slides.pptx` — PowerPoint version with editable text and speaker notes. Upload it to Google Drive and open with Google Slides to get a Slides deck. Figures are images; click builds are flattened.
- `slides.pdf` — static render of every slide, all builds shown.
- `deck.json`, `deck.css`, `slides/*.html` — source. Each slide is one `<section>`; speaker notes are in its `<aside>`.
- Live, editable version: https://claude.ai/artifact/8A12vQ2Bnda3ey7ZyJuzcs

Order: cover → hacks → gap → haufe → fit → detect → steer → agents → heldout → encodes → emotion → training → close.

Regenerate the PPTX with `python3 talk/to_pptx.py <dir containing project/> <workdir> talk/slides.pptx` (needs Chrome and python-pptx; expects the deck files under `project/`).
