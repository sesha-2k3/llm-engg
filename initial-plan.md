# LLM Engineering: A Self-Paced Phase Plan

Progress is gated by **what you can do**, not by what week it is.

**Hardware:** MacBook Pro M4, 16GB unified (120 GB/s) · Kaggle free tier (T4 ×2 / P100) · ~2 rented sessions total.

---

## How to read this plan

Every unit below sorts its resources into four tiers. **This is the most important thing in the document** — a reading list is a menu, not a to-do list.

| Tier | Meaning |
|---|---|
| **▶ CORE** | Do this. In this order. Non-negotiable. |
| **↻ REFRAME** | One alternative explanation of the *same* content. Worth it because a second angle makes it stick — but only one. |
| **📖 LOOKUP** | Open when stuck on a specific thing. Never read cover-to-cover. |
| **⏭ LATER** | Real value, wrong time. Usually makes more sense after you can already build the thing. |

Each unit also ends with a **self-test**. When you can answer those questions, the unit is done — regardless of what you did or didn't read. The questions are the spec; the resources are just one way to meet it.

**The ratio that matters:** across every phase, consumption should be roughly 40% of your hours and building should be 60%. If you're reading more than that, you're procrastinating productively.

### The four-step loop, every unit
1. **Theory** — the CORE resource, once, at 1.5x, no notes.
2. **Reimplement** — blank file, from memory, badly. Then look, then fix.
3. **Measure** — tokens/sec, GB, accuracy. Numbers or it didn't happen.
4. **Write** — a README explaining it to someone one phase behind you.

### The one sentence holding the whole thing together
> A transformer is a stack of matrix multiplies. Training is bandwidth-bound at scale, inference is memory-bound at small batch. Almost everything downstream is a trick to move fewer bytes.

---

## Two courses, used differently

| | Covers | Use as |
|---|---|---|
| **Stanford CS336** — Language Modeling from Scratch | Phases 1–3 | Lecture spine for foundations and hardware. Free on YouTube. |
| **Stanford CS329Z** — Engineering AI Agents (Fall 2026) | Phase 5, plus data work in Phase 4 and safety in Phase 6 | **The spine for Phase 5.** Slides, videos, and both homework repos are public. |

CS329Z's internal pedagogy matches this plan: build RAG, tool use and agent loops from scratch first, *then* learn how DSPy abstracts them. Its lectures are mapped into specific units below.

**Do not start CS329Z before Phase 4 clears.** Agents are more exciting than attention shapes, and that course is good enough to pull you off the foundations. That's the exact failure mode Phase 2 exists to prevent.

---

## Books: what each is actually for

| Book | Role | Read how much |
|---|---|---|
| **Raschka — Build an LLM (From Scratch)** | Phase 1 spine | Ch 1–4 cover to cover. Ch 6–7 in Phase 4. |
| **Chip Huyen — AI Engineering** | Phases 4–5 + eval track | Ch 3–4 (eval), Ch 6 (RAG), Ch 7 (fine-tune decision). Not the whole book. |
| **PMPP, 4th ed.** | Phase 2 | Ch 1–4 required, 5–6 skim. Stop there. |
| **Alammar — Hands-On LLMs** | Visual backup | Lookup only. Don't read linearly. |
| **LLM Engineer's Handbook** | Pipeline view | Optional. Skip if short on time. |

**Free, genuinely required:** The Ultra-Scale Playbook (HF) · How to Scale Your Model (DeepMind) · Kipply's Transformer Inference Arithmetic · RLHF Book (Lambert).

---

# PHASE 0 — Ground Floor ✅
*1–2 sessions*

- Repo scaffolded, gate table in README, `HARDWARE.md` and `LEARNINGS.md` live.
- Kaggle phone-verified, GitHub PAT in Kaggle Secrets, push-from-notebook working.
- Local: `uv`, PyTorch (MPS), MLX + mlx-lm, llama.cpp.
- `sudo sysctl iogpu.wired_limit_mb=12288`

### 🚪 Gate
1. Kaggle notebook → GPU attached → `nvidia-smi` → `git push`, in under 5 minutes.
2. Quantized 8B running locally, tokens/sec printed.

---

# PHASE 1 — Foundations
### *You understand what the model actually is*
*Effort: 3–6 weeks · ~18h consumption, ~20h building*

---

### Unit 1.1 — Transformer architecture

**▶ CORE**
1. **Raschka Ch 3** — attention from scratch (~5h). *You are here.*
2. **Raschka Ch 4** — the full GPT: LayerNorm, GELU, residuals, the block (~4h)
3. **Your own implementation**, blank file, from memory (~6h across two passes)

**↻ REFRAME**
- **Karpathy, "Let's build GPT"** (2h) — watch *after* finishing Ch 3, in one sitting, without coding along. Raschka presents attention; Karpathy derives it from "average the previous tokens." That reframing is what turns a memorized formula into something you could have invented.

**📖 LOOKUP**
- Alammar's "Illustrated Transformer" — when a shape confuses you. Caution: it explains the *encoder-decoder* architecture, not GPT.
- **nanoGPT `model.py`** — read it after Ch 4 as a *diff against your own code*, not as a tutorial. Why fused QKV instead of three projections? Why tied embeddings? Each difference has a real answer.

**⏭ LATER**
- GPT-2 paper, then GPT-1 (30 min each, skim for the argument not the architecture)
- *Attention Is All You Need* — **read last, as history.** It describes an encoder-decoder translation model with post-LN and sinusoidal positions. You will never build it. Reading it to learn transformers will actively confuse you.

**✅ Self-test — eight questions**
1. Why divide by √d_head? What breaks without it?
2. Why does the causal mask use −∞ rather than 0?
3. Where does the KV cache live in this diagram, and why K and V but not Q?
4. Why pre-LN instead of post-LN? What happened to deep post-LN models?
5. Why is `d_ff` typically 4× `d_model`?
6. What breaks if you remove positional encodings entirely?
7. Why are residuals essential rather than nice-to-have?
8. In GQA, which of Q/K/V gets fewer heads, and why can't you do the same to the others?

Plus: write every tensor shape of a forward pass on paper, from memory, for batch=2, seq=6, d_model=8, heads=2.

---

### Unit 1.2 — Tokenization

**▶ CORE**
1. **Karpathy, "Let's build the GPT Tokenizer"** (2h)
2. **Write your own BPE tokenizer** (~4h). Train it on a corpus that includes a non-Latin script.

**📖 LOOKUP**
- HF Tokenizers docs · `tiktoken` source

**⏭ LATER / SKIP**
- SentencePiece paper — only if you go multilingual
- CS336 Lecture 1 — overlaps Karpathy heavily; pick one

> This unit looks boring and is not. You already lost a generation to `<|eot_id|>` not being registered as a stop token. Half of all weird LLM behaviour lives here.

**✅ Self-test**
- Why do LLMs fail at arithmetic, in tokenizer terms?
- Why does trailing whitespace in a prompt change output quality?
- What's the token-per-character ratio for Tamil or Hindi vs English, and what does that cost you in context and in API billing?
- What is a "glitch token" and why does one exist?

---

### Unit 1.3 — Mixture of Experts

**▶ CORE**
- **HF blog, "Mixture of Experts Explained"** (1h). For this phase, that is genuinely enough.

**📖 LOOKUP**
- Mixtral paper (skim the architecture table) · Switch Transformer (the load-balancing loss)

**⏭ LATER**
- DeepSeekMoE / DeepSeek-V3 — revisit in Phase 3 when serving MoE becomes concrete

**Build:** nothing. This is a reading unit at this stage. Instead, run your memory calculator on `--preset mixtral-8x7b` and read the output.

**✅ Self-test**
- Why is Mixtral 8×7B 46.7B parameters and not 56B?
- Why does MoE memory scale with *total* params but decode speed with *active* params?
- Why does that advantage shrink as batch size grows?
- Why does a load-balancing auxiliary loss exist at all?

---

### Unit 1.4 — Modern architectures & scaling laws

**▶ CORE**
1. **Raschka's "Big LLM Architecture Comparison" posts** (2h)
2. **Chinchilla paper** (1h) — the compute-optimal result
3. **Build the architecture atlas** — the deliverable below

**📖 LOOKUP**
- Individual model tech reports. Better habit: **read the model's `config.json` instead.** Every number you need is in it.

**⏭ LATER / SKIP**
- Kaplan 2020 — superseded by Chinchilla; read only for history
- *Are Emergent Abilities a Mirage?* — read as a corrective, after Chinchilla

**✅ Self-test**
- What's the compute-optimal tokens-per-parameter ratio, and why did Llama 3 train far past it?
- Given a fixed FLOP budget, how do you split it between model size and data?
- Name three architectural choices that are near-universal in 2025-era models and say why each won.

---

### Phase 1 Deliverables

| | What | Where |
|---|---|---|
| **A** | Your own GPT-2 (~124M) in one file + your own BPE tokenizer. Train on TinyStories. Loss curve + samples. Debug on the Mac with MPS at tiny scale, then train on Kaggle. | `01-transformer-from-scratch/` |
| **B** | Architecture atlas: 8–10 open models × {norm placement, positional encoding, attention type, FFN activation, dense/MoE, vocab, context}. Pure Mac work. | `02-architecture-atlas/` |
| **C** | Scaling-law experiment: 4 tiny models, increasing size, fixed data. Plot loss vs params log-log. ~4 GPU-hours. | `02-architecture-atlas/` |

### 🚪 Gate
**Write a transformer forward pass from memory on a blank page, shapes included.** Then explain aloud why GQA exists and what it trades away.

---

# PHASE 2 — The Hardware Layer
### *You understand what the model runs on*
*Effort: 3–5 weeks · ~15h consumption, ~25h building · 25–40 Kaggle GPU-hrs + one rented session*

**This is the wall.** Hardest, least glamorous, most valuable. It's where most self-learners quit and plateau permanently at "I call APIs."

About half of this phase is arithmetic on paper, and your M4 is a *better* instrument for that half than a rented A100 — its constraints are tight enough to be visible.

---

### Unit 2.1 — GPU architecture

**▶ CORE**
1. **Horace He, "Making Deep Learning Go Brrrr From First Principles"** (1h) — read this first; it frames everything else
2. **PMPP Ch 1–4** (6h) — the GPU execution model
3. **CS336 "GPUs, TPUs" lecture** (1.5h)

**↻ REFRAME**
- Write 2–3 **Metal** kernels locally via `mlx.core.fast.metal_kernel` — naive matmul → tiled → shared-memory. Threadgroups ≈ blocks, SIMD groups ≈ warps, threadgroup memory ≈ shared memory. When you write CUDA later you'll be translating syntax, not learning concepts.

**📖 LOOKUP**
- PMPP Ch 5–6 (skim) · CUDA C++ Programming Guide — **never read linearly**, it's an API reference

**✅ Self-test**
- What's the ridge point of a chip, and how do you compute it from its specs?
- Why does memory coalescing matter, and what does uncoalesced access cost?
- What is occupancy and when is high occupancy *not* the goal?
- Why does increasing batch size speed up decode but not prefill?

---

### Unit 2.2 — Parallelism

**▶ CORE**
1. **The Ultra-Scale Playbook** — the data / tensor / pipeline parallelism sections (6h). This is the primary text.
2. **Run DDP and FSDP on Kaggle's 2× T4** — real NCCL collectives, free

**📖 LOOKUP**
- ZeRO paper (the three stages) · Megatron-LM (the tensor-split diagrams) · PyTorch FSDP docs

**⏭ SKIP**
- Pipeline parallelism in depth — you will never have hardware where it's the right answer. Know what it is and move on.

> Your two T4s talk over PCIe with **no NVLink**. Measure scaling efficiency at 1 vs 2 GPUs and the ~10–20:1 gap between interconnect and HBM bandwidth becomes visceral. That's why every parallelism strategy exists.

**✅ Self-test**
- Which parallelism strategy for: a model that doesn't fit on one GPU? a dataset that's too slow? an MoE?
- Why does ZeRO-3 cost more communication than ZeRO-1?
- Given your measured 1-vs-2 T4 scaling efficiency, explain the loss.

---

### Unit 2.3 — The physical stack

**▶ CORE**
- One hour. Pull up H100 / H200 / B200 spec sheets and note **memory bandwidth vs FLOPs**, and how that ratio has been getting worse each generation.

**📖 LOOKUP**
- NVLink vs PCIe vs InfiniBand · Semianalysis posts on cluster design

That's the whole unit. It's reference material, not study material.

---

### Phase 2 Deliverables

| | What |
|---|---|
| **A ★** | `roofline-across-three-chips/` — M4 (120 GB/s, no tensor cores) vs T4 (320, FP16 TCs) vs P100 (732, no TCs). **Predict first:** decode tracks bandwidth (P100 wins); prefill favours the T4's tensor cores. Same model, same code. The headline artifact. |
| **B** | Local bandwidth demo: 8B at Q4_K_M, predict 120 ÷ 4.7 ≈ 25 tok/s, measure ~18–22. Repeat at Q8. Ten minutes, whole lesson. |
| **C** | Roofline calculator: config + batch + chip → memory- or compute-bound. Validate against A and B. |
| **D** | Three Triton kernels on Kaggle: vector add, fused softmax, naive matmul. Benchmark vs PyTorch, explain the gap. |

### 🚪 Gate
**Given an arbitrary config, batch size, and chip, predict on paper whether it's memory- or compute-bound — then run it and be right. Twice, on different chips.**

---

# PHASE 3 — Inference & Efficiency
### *You can make it fast and small*
*Effort: 4–6 weeks · ~18h consumption, ~30h building · mostly Mac*

Highest-value phase for employability, and the one your Mac suits best — llama.cpp and GGUF were essentially born on Apple Silicon.

---

### Unit 3.1 — Sampling & generation

**▶ CORE**
- Implement temperature, top-k, top-p and min-p yourself on your Phase 1 model (~2h). Reading about sampling teaches you less than one afternoon of implementing it.

**📖 LOOKUP**
- HF `generate` source · *The Curious Case of Neural Text Degeneration* (the nucleus sampling paper)

**✅ Self-test**
- What does top-p do that top-k can't, and vice versa?
- Why is beam search wrong for open-ended generation but right for translation?
- Why did your Llama run write both sides of a conversation? (You know this one.)

---

### Unit 3.2 — Inference math ★

**▶ CORE**
- **Kipply, "Transformer Inference Arithmetic"** — read it three times (3h). This is the single most important document in Phase 3.
- **How to Scale Your Model** (DeepMind) — the roofline and arithmetic-intensity chapters

**✅ Self-test**
- Compute TTFT and inter-token latency for a given model, prompt length, and chip.
- Why is prefill compute-bound and decode memory-bound?
- At what batch size does decode stop being memory-bound?
- Why is prefill throughput meaningless below ~512 prompt tokens? (You measured this.)

---

### Unit 3.3 — Efficient attention & KV caching

**▶ CORE**
1. **FlashAttention 2** — read the figures and the IO-complexity argument, not every kernel detail (2h)
2. **PagedAttention / vLLM paper** (1h)
3. **Implement KV caching yourself**, then simple tiled attention (~6h)

**📖 LOOKUP**
- GQA & MQA papers · Multi-head Latent Attention (DeepSeek-V2) · sliding window (Mistral)

**Hardware note:** FlashAttention 2 needs sm_80+. Neither your Mac nor Kaggle can run it. Study it, implement a tiled version, then rent one session to profile the real thing.

**✅ Self-test**
- Why is FlashAttention faster without changing the math?
- What does PagedAttention solve that naive KV allocation doesn't?
- Compute KV cache size for a config at 8k, 32k, 128k context. When does it exceed the weights?

---

### Unit 3.4 — Quantization

**▶ CORE**
1. **MIT 6.5940 quantization lectures** (3h) — best resource that exists
2. **llama.cpp GGUF quant-type documentation** (30 min) — then quantize things yourself

**📖 LOOKUP**
- GPTQ, AWQ, SmoothQuant, LLM.int8() — read the *method* sections only, skip the experiments
- QLoRA's NF4 — revisit properly in Phase 4

**✅ Self-test**
- Why isn't 4-bit quantization 0.5 bytes per parameter? Derive the real bits-per-weight for group size 64 with fp16 scale and bias.
- What are outlier features and why do they break naive INT8?
- Why does Q4_K_M keep some tensors at higher precision?
- Why quantize weights but keep activations in fp16?

---

### Unit 3.5 — Serving engines

**▶ CORE**
- **vLLM docs** + actually run it on Kaggle (3h). Learn continuous batching by watching it work.

**📖 LOOKUP**
- SGLang (RadixAttention) · TensorRT-LLM · Ollama · speculative decoding (Leviathan et al.) · Medusa

**✅ Self-test**
- What does continuous batching change versus static batching?
- Why does speculative decoding work, and when does it lose?
- What's the throughput/latency tradeoff knob in a serving system, and who should choose it?

---

### Phase 3 Deliverables

| | What |
|---|---|
| **A** | `04-inference-internals/` — your own KV cache + naive continuous batcher. Measure the gap vs vLLM. Runs on the Mac. |
| **B ★** | `05-quantization-lab/` — one 8B model × {FP16, INT8, AWQ-4bit, Q4_K_M} × {M4, T4, P100}. Memory, tok/s, eval score. **A quantization × hardware matrix that almost nobody publishes.** |
| **C** | Serving comparison: llama.cpp (Mac) vs vLLM (Kaggle) vs SGLang (rented). p50/p99 under load, hardware labelled on every number. |
| **D** | **Track A begins:** your reusable eval harness. Every later phase plugs into it. |

### 🚪 Gate
**Take a model that "doesn't fit" on your 16GB Mac, serve it locally, and defend a quality-vs-speed-vs-memory chart.** "Why AWQ over GPTQ here?" must have an answer grounded in your own numbers.

---

# PHASE 4 — Training & Adaptation
### *You can change what the model does*
*Effort: 4–7 weeks · ~20h consumption, ~40h building · Kaggle sufficient throughout*

**Workflow:** build and debug the pipeline locally with MLX-LM (slow but real LoRA on 7–8B), then run training on Kaggle with Unsloth. Never debug on quota'd compute.

**bf16 gap:** T4 and P100 are fp16-only. Recipes assuming bf16 need edits and may show loss instability. Document it — it's a real production consideration.

---

### Unit 4.1 — Should you fine-tune at all?

**▶ CORE**
- **AI Engineering Ch 7** (1.5h). The answer is usually *no* — try prompting and RAG first. Learning when not to fine-tune is worth more than learning how.

**✅ Self-test**
- Name three problems fine-tuning solves and three it doesn't.
- When is RAG strictly better? When is a bigger model strictly better?

---

### Unit 4.2 — PEFT

**▶ CORE**
1. **LoRA paper** (1h)
2. **Raschka's LoRA-from-scratch posts** (2h) — then implement it yourself on your Phase 1 model (~4h)

**📖 LOOKUP**
- QLoRA (the NF4 and paged-optimizer sections) · PEFT library docs

**⏭ SKIP initially**
- DoRA, the full PEFT survey — come back only if LoRA underperforms

**✅ Self-test**
- Why does low-rank adaptation work? What assumption about weight updates is it making?
- How do rank and alpha interact? What does scaling actually control?
- Why does QLoRA's memory saving come mostly from the optimizer state, not the weights?

---

### Unit 4.3 — Instruction tuning

**▶ CORE**
1. **Chat template documentation** for your target model (1h). Seriously. This is where your bugs will live.
2. **LIMA paper** (1h) — quality beats quantity
3. **Build your dataset** — this is 60% of the phase

**📖 LOOKUP**
- FLAN · Self-Instruct · Alpaca and ShareGPT formats

**✅ Self-test**
- Write your target model's chat template from memory, special tokens included.
- Why does masking the prompt tokens in the loss matter?
- What goes wrong if train-time and inference-time templates differ by one newline?

---

### Unit 4.4 — Data ★ *(new — via CS329Z)*

This unit didn't exist in the original syllabus and it's the one most likely to decide whether your fine-tune works.

**▶ CORE**
1. **CS329Z Lecture 11 — "Data for Agentic Systems"** (1.5h): traces, demonstrations, feedback, data flywheels, synthetic generation
2. **CS329Z Lecture 12 — "Data Selection & Quality"** (1.5h): filtering, selection, tiny-but-targeted benchmarks, annotation practice

**📖 LOOKUP**
- Shankar, "Data Flywheels for LLM Applications" · "Who Validates the Validators?"

> I told you 60% of fine-tuning effort goes into data, then gave you no resources for it. These two lectures are that missing 60%. Zero GPU-hours.

**✅ Self-test**
- How do you find the *most informative* 1,000 examples in a pool of 100,000?
- What's a data flywheel and what's the minimum viable version for your project?
- How do you tell whether a synthetic dataset is teaching the task or teaching the generator's quirks?

---

### Unit 4.5 — Preference alignment

**▶ CORE**
1. **DPO paper** (1.5h)
2. **TRL docs** + run one DPO pass (3h)

**📖 LOOKUP**
- RLHF Book (Lambert) — specific chapters as needed · KTO, ORPO, SimPO · InstructGPT for the RLHF origin story

**⏭ SKIP**
- PPO implementation details. Understand why DPO replaced it and move on.

**✅ Self-test**
- Why does DPO skip the reward model, and what does that cost?
- What is the KL term doing, and what happens as beta → 0?
- Why do aligned models get more verbose? (You saw this in your Llama output.)

---

### Unit 4.6 — RL for reasoning *(optional)*

**▶ CORE (if doing it)**
- **GRPO section of DeepSeekMath / DeepSeek-R1** (1h)

Skip this unit entirely if Phase 4 has exhausted you. It's genuinely optional and returns in Phase 5's optimization unit.

---

### Phase 4 Deliverable

`06-finetuning/` — a real fine-tune on a domain you care about. Dataset construction → LoRA SFT → DPO pass → eval vs base → merge → GGUF export → **run it locally on the Mac.** Trained on a T4, served on your laptop.

**Document the failures**: the loss spike, the wrong chat template, the fp16 overflow, the model that learned verbosity instead of correctness. That write-up is worth more than the model.

### 🚪 Gate
**A fine-tuned model that measurably beats its base on an eval set you built yourself — and you can explain why the gain is real and not contamination or a judge artifact.**

---

# PHASE 5 — Systems on Top
### *You can build things people use*
*Effort: 5–8 weeks · almost entirely Mac and API work*

**Spine: Stanford CS329Z, Fall 2026.** Slides, videos, and both homeworks are public. The unit structure below follows its sequence, which is tested. Chip Huyen's book supplies depth where CS329Z moves fast.

You arrive here with foundations almost nobody in this space has, which means you'll build these far better than the average practitioner.

---

### Unit 5.1 — The landscape

**▶ CORE**
1. **CS329Z L1** — anatomy of an agent, workflows vs agents (1.5h)
2. **Anthropic, "Building Effective Agents"** (1h) — read it twice

**📖 LOOKUP**
- Lilian Weng, "LLM Powered Autonomous Agents" · "AI Agents That Matter" (the sceptical corrective)

**⏭ SKIP**
- CS329Z L2, "LLMs for Builders" — it compresses Phases 1–3 into one lecture for people who skipped them. You didn't.

---

### Unit 5.2 — RAG

**▶ CORE**
1. **CS329Z L3** (1.5h) — indexing, chunking, contextual retrieval, RAPTOR, HNSW, BM25→DPR→hybrid, reranking, ColBERT, agentic RAG, failure modes
2. **AI Engineering Ch 6** (2h)
3. **Build it bare-metal** — embedding model + FAISS, no framework (~8h)

**📖 LOOKUP**
- Original RAG paper · DPR · ColBERT · Anthropic's Contextual Retrieval post · RAGAS

**⏭ LATER**
- LlamaIndex / Haystack — only after the bare-metal version works, so you can see what they hide

> RAG failures are usually *retrieval* failures, not generation failures. Instrument retrieval separately or you'll spend weeks tuning prompts to fix a chunking bug.

**✅ Self-test**
- What does hybrid search fix that dense-only doesn't?
- Why does a reranker help even with good retrieval?
- Compute recall@k for your own corpus. What's your ceiling, and is it retrieval or generation limiting you?

---

### Unit 5.3 — Tool use & function calling

**▶ CORE**
1. **CS329Z L4** (1.5h) — Toolformer, Gorilla, ToolLLM, REST→function calling→MCP, BFCL/ToolBench/τ-bench
2. **MCP specification** + build one MCP server (~4h)

**📖 LOOKUP**
- Toolformer · Gorilla papers

---

### Unit 5.4 — Agent loops & design patterns

**▶ CORE**
1. **Write the agent loop from scratch** — ~150 lines: LLM call → parse tool call → execute → append observation → repeat. Do this *before* the lecture.
2. **CS329Z L6** (1.5h) — five workflow patterns, ReAct/Reflexion/CodeAct/ReWOO, context management: event logs, compaction, observation masking
3. **ReAct paper** (1h)

**📖 LOOKUP**
- Reflexion · CodeAct · LangChain's context-engineering writing

---

### Unit 5.5 — Frameworks

**▶ CORE**
- **CS329Z L5** (1.5h) — live DSPy and LangGraph demos, plus the lecture's code repo. Then rebuild your Unit 5.4 loop in LangGraph and write up what the framework bought and what it cost.

**📖 LOOKUP**
- DSPy paper · LangGraph docs · "HarnessTax: How Much Does the Harness Matter?"

---

### Unit 5.6 — Memory ★ *(new — via CS329Z)*

Another gap neither your original syllabus nor my earlier draft had. It's the difference between a chatbot and an agent that accumulates competence.

**▶ CORE**
- **CS329Z L7** (1.5h) — the four memory types (working, episodic, semantic, procedural) and four architecture patterns: skill libraries, tiered hierarchies (MemGPT), reflective consolidation, maintenance

**📖 LOOKUP**
- MemGPT · Cognitive Architectures for Language Agents · Generative Agents

**✅ Self-test**
- Which memory type does a vector store actually implement?
- What's the forgetting problem, and why is it a *feature* requirement?
- Why does over-personalization become a failure mode?

---

### Unit 5.7 — Multi-agent

**▶ CORE**
1. **CS329Z L8** (1.5h) — orchestrator/swarm/hybrid, handoffs, A2A, task ledgers
2. **"Why Do Multi-Agent LLM Systems Fail?"** (1h) — read this *before* building anything multi-agent

**⏭ SKIP**
- Building a multi-agent system, unless your project genuinely needs one. The literature on when it hurts is more useful than the frameworks.

---

### Unit 5.8 — Reasoning & optimization

**▶ CORE**
1. **CS329Z L9** (1.5h) — context optimization (bootstrapped few-shot, MIPROv2, GEPA, TextGrad), weight optimization (SFT on rollouts, GRPO, on-policy distillation), and **when to optimize prompts vs weights**
2. **Chain-of-Thought + Self-Consistency papers** (1h)
3. **DSPy-optimize one pipeline** (~4h)

**📖 LOOKUP**
- GEPA · MIPROv2 · Tree of Thoughts · DeepSeek-R1 · o-series system cards

**✅ Self-test**
- Given a pipeline, decide: optimize the prompt or the weights? Justify with cost.
- Why does self-consistency work, and what does it cost per answer?

---

### Unit 5.9 — Evaluation ★

The strongest part of CS329Z, and where Track A goes formal.

**▶ CORE**
1. **CS329Z L13** (1.5h) — the **4-tuple framework**: request, environment, stopping criteria, scorer
2. **CS329Z L15** (1.5h) — grader types, judge prompt design, known biases, pairwise vs pointwise, **pass@k vs pass^k**
3. **AI Engineering Ch 3–4** (3h)
4. **Self-host Langfuse** (Docker on the M4) and trace your RAG app end to end (~4h)

**📖 LOOKUP**
- "Demystifying Evals for AI Agents" (Anthropic) · MT-Bench / Chatbot Arena · lm-evaluation-harness · tinyBenchmarks · τ-bench, SWE-bench, WebArena · OpenTelemetry GenAI conventions

**✅ Self-test**
- Decompose one of your own tasks into the 4-tuple.
- What's the difference between pass@k and pass^k, and which does a user care about?
- Name three LLM-as-judge biases and a mitigation for each.
- Does your eval suite catch a regression you deliberately introduce?

---

### Unit 5.10 — Coding agents *(optional)*

**▶ CORE (if doing it)**
- **CS329Z L18** (1.5h) — SWE-agent, Claude Code, OpenHands architectures; scaffolds as design decisions

Worth it if you want to work on coding agents. Skip otherwise.

---

### Phase 5 Deliverables

| | What |
|---|---|
| **A** | **CS329Z HW1** — `assignment1-harness` (public repo) |
| **B** | **CS329Z HW2** — `assignment2-harness` (public repo) |
| **C** | `08-rag/` — RAG over a corpus you know well enough to catch it lying. **Write 50 hand-made Q&A pairs before building.** Ablate: chunking, dense vs hybrid, ± reranker, ± contextual retrieval. |
| **D** | `09-agents/` — from-scratch loop, then LangGraph rebuild, plus one MCP server you actually use |
| **E** | `10-eval-harness/` — your Phase 3 harness matured, Langfuse tracing live |

Doing both homeworks is better than inventing your own exercises — they're more rigorous than anything you'd assign yourself.

### 🚪 Gate
**A deployed system someone other than you has used, with tracing and an eval suite that catches regressions before users do.**

---

# PHASE 6 — Specialization
### *Pick two. Skip the rest without guilt.*
*3–5 weeks per branch*

**Given your hardware, Branch B is the natural first pick.** Branch C is the cheapest second — near-zero GPU, and CS329Z L17 does most of the teaching.

---

### Branch A — Multimodal *(most GPU-hungry)*

**▶ CORE:** CLIP (1h) → **LLaVA** (1h, simplest architecture to grasp) → fine-tune a small VLM
**📖 LOOKUP:** Flamingo (cross-attention approach) · Qwen-VL / Qwen-Omni reports · Whisper via whisper.cpp
**Deliverable:** `11-multimodal/` — narrow document understanding: invoices, forms, handwritten notes, **Indic-script signage**. Genuinely underserved niche.

---

### Branch B — Edge *(your strongest — nearly all local)*

**▶ CORE:** MIT 6.5940 (the pruning, distillation and on-device lectures) → llama.cpp internals → ship to a real device
**📖 LOOKUP:** Phi · Gemma small · Qwen 0.5B/1.5B · MobileLLM · SmolLM · ExecuTorch · MLC-LLM · Core ML and the Apple Neural Engine
**Deliverable:** `12-edge/` — run on the most constrained device you can reach (Android via MLC-LLM or Termux, or a Pi). Report tok/s, memory, **thermal throttling, battery**. Add your M4 as a data point — 120 GB/s vs a phone's ~50 GB/s is the same roofline story one tier down.

---

### Branch C — Security & Privacy *(near-zero GPU)*

**▶ CORE:**
1. **CS329Z L17** (1.5h) — privacy risks of tool access, indirect prompt injection, red-teaming, sandboxing, permission models, output guardrails, human-in-the-loop
2. **OWASP Top 10 for LLM Applications** (1h) — the canonical checklist
3. **Red-team your own Phase 5 RAG app**

**📖 LOOKUP:** Simon Willison's prompt-injection archive (the definitive ongoing record) · the *lethal trifecta* (private data + untrusted content + external comms) · garak, PyRIT · PrivacyLens
**Deliverable:** `13-security/` — indirect injection via a poisoned document. What worked, mitigations, re-test. Honest security write-ups are rare and get noticed.

---

### Branch D — Frontier architectures

**▶ CORE:** Mamba-2 (2h) → *The Annotated S4* → implement one minimal version
**📖 LOOKUP:** RWKV · Jamba · linear/hybrid attention · diffusion LMs
**Deliverable:** one architecture, minimal implementation, and the explainer you wish had existed. Note: Mamba reference implementations need CUDA-only selective-scan kernels — use Kaggle, or a slow pure-PyTorch version on the Mac for understanding.

> Ages fastest of the four. That's fine — the skill is *placing a new technical report*, not memorizing SOTA.

### 🚪 Gate
**Two branches with real, benchmarked, documented artifacts.** Not four half-finished ones.

---

# PHASE 7 — Capstone & Signal
*4–6 weeks*

**The version that suits your hardware and tells a sharper story:** a domain-specific assistant that runs **entirely on a 16GB laptop** — 4-bit model via llama.cpp, local embeddings, hybrid RAG, agentic tool use over MCP, local Langfuse, real eval suite. Then publish the quality and latency comparison against a cloud-served version.

"I built this to run entirely on-device and here's what it cost me" beats another cloud RAG demo, and it's the natural culmination of the constraint you've worked under from Phase 0.

Then **present it**: a 20-minute recorded walkthrough, or a meetup talk. Chennai has active Python and ML groups; PyCon India takes first-time speakers.

### 🚪 Gate
Someone in the field watches it, asks a hard follow-up — and you enjoy answering.

---

## Continuous tracks

**Track A — Evaluation.** Starts Phase 3, formal in Phase 5 Unit 5.9. From Phase 3 onward, every deliverable answers: *did it get better, and how do I know?* Evals are the moat — anyone can call an API; the person who knows whether the output improved is the engineer.

**Track B — Papers.** ~2/week, any phase. Three-pass method: skim structure → read figures and results → read methods only if implementing. **CS329Z's required readings substitute for the Applications cluster below** — don't double up.

| Cluster | Papers | Phase |
|---|---|---|
| Foundations | Attention Is All You Need · GPT-2 · GPT-3 · Chinchilla · LLaMA 3 · Switch Transformer · Mixtral · DeepSeek-V3 | 1 |
| Systems | FlashAttention 2 · PagedAttention · GQA · Megatron-LM · ZeRO · Speculative Decoding | 2–3 |
| Compression | LLM.int8() · GPTQ · AWQ · QLoRA · SmoothQuant | 3 |
| Training | LoRA · InstructGPT · DPO · DeepSeek-R1 · LIMA | 4 |
| Applications | RAG · ReAct · CoT · Self-Consistency · Toolformer · CLIP · LLaVA | 5 *(← CS329Z covers these)* |
| Frontier | Mamba-2 · Jamba | 6 |

**Track C — Writing.** One public write-up per phase. Blog, dev.to, or long-form README.

---

## Compute at a glance

| Phase | Kaggle free tier | Rent |
|---|---|---|
| 1 Foundations | Fully sufficient | — |
| 2 Hardware | ~90% — CUDA, Triton, 2× T4 multi-GPU | One session: Nsight profiling |
| 3 Inference | Mostly Mac; T4/P100 for the matrix | One session: FlashAttention 2 + representative serving benchmark |
| 4 Adaptation | Fully sufficient — QLoRA on 8B fits one T4 | Optional |
| 5 Systems | Barely needed | — |
| 6 A / B / C / D | Tight / none / none / needed | A likely one session |

**Total rented: ~two 6-hour sessions, ≈₹800.** The hardware was never the constraint.

---

## The minimum viable path

If life compresses: **Phases 1 → 2 → 3 → 4**, plus one Phase 6 branch, is complete and defensible. Phase 5 is the most widely taught material and the easiest to absorb on the job — and CS329Z will still be there.

Phases 2 and 3 are the opposite: nobody teaches them and almost nobody has them.

**If you only ever finish Phase 3, you are already more useful than most people with "LLM" on their résumé.**

---

## Repo conventions

```
llm-engineering-journey/
├── README.md         ← gate table, hardware note, project links
├── LEARNINGS.md      ← one line per insight, append-only
├── HARDWARE.md       ← setup, wired-memory tweak, Kaggle workflow, quota log
├── phase-N-.../
├── notes/            ← one .md per paper
└── benchmarks/       ← every measurement, reused across phases
```

**Gate table, not a calendar** — it advertises capabilities rather than activity.

**Per-project README** — the two sections that carry disproportionate weight:
- **"What I got wrong first"** — everyone shows the working version; almost nobody shows the debugging, and that's what reads as real experience.
- **Hardware on every number** — *"18 tok/s (M4, Q4_K_M, 120 GB/s) vs 41 tok/s (P100, same quant)"* is a result. *"18 tok/s"* is noise.

**Habits:** commit small and often · push negative results ("rank 64 gave no gain over rank 16" is a finding) · charts over paragraphs · note MPS vs CUDA divergences where they bit you · log weekly Kaggle spend.

---

## Two warnings

**Don't chase releases.** New models drop weekly and it will feel like falling behind. It isn't. Phases 1–4 have been stable for three years; model names are noise on top.

**Phases invite drifting the way calendars invite rushing.** Soft ceiling: if a phase passes eight weeks, clear the gate with whatever you have and move. Momentum is a real resource.