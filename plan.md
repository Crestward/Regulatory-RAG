# AI Portfolio Projects — Build Plan

_For Oladimeji Adeyemi · researched 2026-11-25 · targets: AI/GenAI engineer, AI security engineer, data engineer (UK / NZ / Canada; fintech, agentic, on-device)_

Three new projects chosen to fill the **gaps in your existing four** (Governed Warehouse Intelligence, Falcon, Keel, EdgeMoE) — not to repeat them — and to match what the roles you ranked highest actually reward.

---

## What hiring managers reward in 2026

- **An eval suite is the single rarest, most impressive signal.** "Most AI engineers ship without evaluation." An `evals/` directory with a **results table in the README** (Promptfoo/Braintrust) is what stands out, and **a live URL with a real eval suite beats a repo with 200 stars.**
- **AI security is where the heat moved.** OWASP LLM Top 10 **2026** keeps prompt injection at **#1** and pushes **excessive agency to #3** ("agentic deployments are where the damage is landing"), and **MCP is a brand-new attack surface** (tool poisoning, tool shadowing, rug-pull).
- **RAG + reliable agent loops** are still the top applied skills — **but you already cover these** (graph-RAG in Governed Warehouse; multi-agent + MCP in Falcon), so new projects fill gaps instead of repeating.

### Gaps in your current four projects

1. Your biggest differentiator — **red-teaming / AI security — is invisible** (locked inside Becvora, no public artifact).
2. **No published eval numbers** (Governed Warehouse's are still "pending") and **no live-URL deployment**.
3. **No fine-tuning / model-customization** evidence anywhere.

Each project below closes one gap.

---
]

## 2. Deployed, fully-evaluated regulatory-RAG assistant — live URL + observability

**What:** a production RAG/agent app over a **public financial corpus** (FCA/PRA handbook, or SEC / Companies House filings), **deployed at a live custom-domain URL**. First-class `evals/`: golden Q&A set, planted trap/deprecated-source cases, retrieval-recall scored separately from answer-accuracy, ablations, bootstrap confidence intervals, regression gating in CI — plus a **live observability dashboard** (traces, cost, latency, groundedness scores).

**Why:**

- Lands the two biggest hiring signals at once — **a real eval suite + a live deployed URL** — which your portfolio (mostly repos, on-device) currently lacks.
- The regulatory/fintech corpus ties it to your bank targets.
- **Pragmatic shortcut:** build it as the *published, deployed* evolution of `warehouse-qa`, so you finally publish those pending numbers instead of starting over.

**Signals demonstrated:** production RAG, evals-as-first-class, observability, deployment, fintech/regulatory domain.

**Scope:** ~3–4 weeks.