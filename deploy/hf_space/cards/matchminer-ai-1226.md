---
title: MatchMiner-AI 1226
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
startup_duration_timeout: 2h
pinned: false
license: cc-by-nc-nd-4.0
short_description: Synthetic-patient trial matching, with MedGemma 2
models:
  - ksg-dfci/TrialSpace-1226
  - ksg-dfci/MatchEval-1226
  - unsloth/medgemma-2-E4B-it-GGUF
  - google/gemma-4-E4B-it
datasets:
  - ksg-dfci/mmai-synthetic-1226
tags:
  - clinical-trials
  - oncology
  - synthetic
  - matchminer-ai
---

# MatchMiner-AI 1226

The [MatchMiner-AI](https://github.com/kenlkehl/matchminer-ai-kehl) dashboard on the synthetic data of the
[MatchMiner-AI 1226 release](https://huggingface.co/collections/ksg-dfci/matchminer-ai-1226-6b02079780cbeb2146ee081c),
on a small GPU: retrieval, scoring and, once it has loaded, the LLM tasks run here, with Google's
[MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it). Until then, or instead, the LLM tasks can use
[OpenRouter](https://openrouter.ai) with your own API key, for any model. MatchMiner-AI ranks patient-cohort pairs
for human review: it is a research tool, not an eligibility engine, and nothing it shows is medical advice.

**All patients here are synthetic.** Do not enter real patient information.

## What runs

- **Retrieval:** [TrialSpace-1226](https://huggingface.co/ksg-dfci/TrialSpace-1226) embeds the patients and cohorts.
- **Scoring:** [MatchEval-1226](https://huggingface.co/ksg-dfci/MatchEval-1226), the decision model, answers the match,
  boilerplate and per-criterion questions (in float16 on this Space's T4).
- **LLM tasks** (summaries, checks, the chat assistant):
  - **By default, MedGemma 2 E4B on this Space's T4:** Unsloth's 4-bit GGUF
    ([`unsloth/medgemma-2-E4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF), 5 GB) served by
    llama.cpp, with a context of up to 128K tokens and thinking off (Data and models' Reasoning turns it on, slowly on a T4). It
    starts a few minutes after the Space wakes; Data and models shows its progress. Nothing it is sent leaves the
    Space.
  - **Or OpenRouter with your own API key, at your own risk**, for any model, also while MedGemma loads. Paste the key on Data and models; the key
    and the synthetic data the tasks send then go to OpenRouter under your account, which is billed for them. The
    Space keeps the key only in memory for your browser session and never shows it again. Nemotron 3.5 Super
    (`nvidia/nemotron-3.5-super-vl`), Claude and open models are offered, and any OpenRouter model ID may be typed.
- **Data:** [mmai-synthetic-1226](https://huggingface.co/datasets/ksg-dfci/mmai-synthetic-1226), downloaded at
  startup, with its guideline catalogs (NCI PDQ) when it has them.

The Space sleeps after five hours without visitors. After it wakes, it needs a while before it serves (it downloads
the data and models and builds its search index). Clinical trial management edits are shared by everyone using the
Space and do not survive a restart.

## Use it from your own LLM (MCP)

The Space serves an [MCP](https://modelcontextprotocol.io) endpoint, so your own LLM harness can search and rank
these synthetic trials and patients: **`https://ksg-dfci-matchminer-ai-1226.hf.space/mcp`**, no sign-in. The Space
runs retrieval, the decision model and trial management; for the LLM steps (LLM checks of a pair, per-criterion
checks, structured extraction) its tools return the app's own prompts for your model to answer. The Space never calls
an LLM for these tools. Open this page first if the Space is asleep.

- **Claude Code:** `claude mcp add --transport http matchminer-ai https://ksg-dfci-matchminer-ai-1226.hf.space/mcp`
- **ChatGPT:** add a custom connector (developer mode) with that URL and no authentication.

The app's Data and models tab shows the same setup. Results are research screening signals, not eligibility
determinations.

## Code

The Space installs the commit of the repository named in `MMAI_COMMIT`; its own files are the repository's
`deploy/hf_space/space/`, with this card and the Dockerfile's lite variant (the app with llama.cpp but no vLLM; see
`docs/apps/hf-space.md` there). A push to the repository's main branch
that changes the app republishes them, which rebuilds the Space.

## Licenses

- The app's code, TrialSpace-1226 and mmai-synthetic-1226: CC BY-NC-ND 4.0.
- MatchEval-1226: LFM Open License v1.0 (fine-tuned from LiquidAI's d1-2B).
- MedGemma 2 E4B (Unsloth's GGUF of Google's model): Google's
  [Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms).
  Gemma 4 E4B's tokenizer, which counts prompt lengths: Apache 2.0.
- Models used through OpenRouter: their own licenses and OpenRouter's and the providers' terms.
- Trial listings: ClinicalTrials.gov (U.S. National Library of Medicine). Drug classes: NCI Thesaurus (CC BY 4.0).
- Guideline catalogs: machine extractions from NCI's PDQ® cancer treatment summaries (Health Professional Versions),
  cited to them. They are not PDQ summaries and are not endorsed by NCI. PDQ® is a registered trademark of the U.S.
  Department of Health and Human Services.
