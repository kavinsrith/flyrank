# Paper design notes (ML-11)

How I chose the format for the deployed paper (https://kavinsrith.github.io/flyrank-ml-track/).

## What I looked at

- **Distill-style web articles.** Distill is the reference for ML research written for the web. Patterns worth borrowing: a strong title block (title, one-line subtitle, author, affiliation, date), a short abstract up front, numbered figures with captions that make sense on their own, and numbered citations linking to a references list.
- **arXiv's HTML papers and their accessibility guidance.** arXiv now renders papers as HTML and asks for real semantic headings, real tables (not images of tables), alt text on every figure, and layouts that reflow on phones.
- **Model cards (Mitchell et al., 2019).** A one-table summary of intended use, out-of-scope use, evaluation and known failure modes. It fits a decision-support model that will be read by non-ML people, so it's in Appendix A.

## Choices

| Choice | Why |
|---|---|
| Section order follows the ML-11 card exactly | It's the rubric; reviewers look for those headings. |
| 5-sentence abstract (question, data, method, result, framing) | Card requirement, and it forces the honest "mixed result" into the summary. |
| Every figure is a `<figure>` with a numbered caption and alt text | Captions carry the takeaway; alt text for screen readers. |
| Tables are HTML tables with numbered captions above them | Readable, copyable, accessible. Numeric columns right-aligned. |
| Numbered citations resolved at build time | The build fails on a missing or unused reference, so the list can't drift. |
| Sticky contents sidebar on wide screens, inline list on phones | Long page, people jump to Results and Recommendations. |
| Serif body, sans-serif headings and captions, single 700px column | Comfortable line length for long reading. |
| Static HTML on GitHub Pages, built from `work/capstone_report.md` | One source of truth in the repo; no third-party hosting. |
| Figures 3-4 drawn from `work/outputs/validation_metrics.json` | Numbers in the charts come from the committed receipt, not retyped. |

## Public-safety pass

Before each deploy: grep the built page for domains, `http` links other than flyrank.ai / GitHub / Hugging Face, raw query text and client names. Only pseudonymized IDs and aggregates appear.
