# GPU Training Notebooks

Train an LLM, then actually serve it — for free. **57 self-contained notebooks** covering the full
lifecycle: distributed fine-tuning, DPO/GRPO alignment, LLM-as-judge evaluation, multimodal
training, and a complete **23-notebook serving track** (vLLM, quantization, speculative decoding,
observability, capacity planning, structured output, multi-LoRA, long context, MoE, RAG/agents,
production hardening, **NVIDIA vs AMD** hardware modeling, **how the optimizations compose**, and **vision-language serving**).
Everything is sized for **Kaggle's free 2×T4** or **Colab's free T4**, with small open models
(Qwen2.5-0.5B class) — and **18 of the serving notebooks need no GPU at all**.

**Browse with one-click Colab links:** [sugeerth.github.io/gpu-training-notebooks](https://sugeerth.github.io/gpu-training-notebooks/)

<p align="center"><a href="https://sugeerth.github.io/gpu-training-notebooks/"><img src=".github/demo.png" alt="GPU Training Lab site: 45 notebooks, 23-notebook serving track" width="880"></a></p>
<p align="center"><b><a href="https://sugeerth.github.io/gpu-training-notebooks/">Browse the notebooks and the browser tools →</a></b> · <b><a href="https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html">Will it train? →</a></b></p>

**Browser tools, no install and no GPU:**

- [**Will it fit?**](https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-fit.html)
  — the 30-second version. Model + GPU + conversation length → whether it fits and how many people
  can talk to it at once, with the memory split the way an engine's startup log splits it.
- [**Will it train?**](https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html)
  — the training side, for **29 current open models** (Qwen3.5/3.6/3.8, Qwen4, Gemma 4, gpt-oss,
  Ministral 3, GLM-4.7, Llama 3), each counted tensor by tensor from its safetensors headers. Pick
  Full/LoRA/DoRA/QLoRA/GaLore, SFT/DPO/SimPO/KTO/GRPO, an optimizer, a precision and the kernels you'd
  use, on a GPU or a one-click platform (Colab, Kaggle 2×T4, a 4090, an 8×H100 node). You get every byte
  of a training step **animated phase by phase**, a **perf-gains ladder** from a naive PyTorch loop to a
  fully tuned one (memory and throughput at each step), the biggest model each setup can train, a
  sequence × batch heatmap and a model × method matrix. **Online RL** (GRPO, DAPO, RLOO, PPO) shows how each step
  splits between sampling rollouts and the policy update, with HF `generate` or colocated vLLM, chunked group
  sampling and optimizer sleep. An **auto-tuner** searches tens of thousands of setups and gives, for each
  method, the fastest one that fits. Run
  [Will_It_Train_Measured](Will_It_Train_Measured.ipynb) on **Colab or Kaggle** and it **projects real
  measurements back onto the page**: the measured ladder, the measured memory trace over the predicted one,
  a predicted-vs-measured scatter, and the real utilization of your GPU.
  It's all free: *Run all* on a free Colab or Kaggle T4 (quick mode takes about 10 minutes; no restarts, no tokens,
  and progress survives a crash), or on your own GPU with
  `uv run https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/scripts/will_it_train_measure.py`.
  **A free week** shows how far Kaggle, Studio Lab and Colab's free GPUs get your run: auto-tuned for each one,
  laid out against their session limits, in tokens per week toward your goal. **Share** your measurements and they join
  the **community chart**: everyone's runs, predicted vs measured, per GPU. It works through a GitHub issue and a bot
  that validates the numbers, so no server and no keys.
- [**RL Playground**](https://sugeerth.github.io/gpu-training-notebooks/demo/rl-playground.html)
  — reinforcement learning you can watch. Draw a grid world and see Q-learning, SARSA or value iteration
  learn it square by square, race five exploration strategies against your own candy-machine strategy, and
  click right/wrong answers to see how GRPO, Dr. GRPO, RLOO, QAE and Pass@k share out credit. Its JavaScript
  is tested against `pocketrl` to agree exactly (`tools/test_playground.py`).
- [**Inference Lift**](https://sugeerth.github.io/gpu-training-notebooks/demo/inference-lift.html)
  — a real LLM made ~15× faster one measured step at a time, with the profiler's breakdown, a roofline
  calculator, a **speculative decoding simulator** (race it against plain decoding, and watch the acceptance rule
  reproduce the big model's distribution exactly), and every attention variant scored by perplexity. Drop in the
  JSON your own Colab run saves and the page redraws with your hardware. Its math is tested against `pocketinfer`
  (`tools/test_inference_lift.py`).
- [**The Serving Console**](https://sugeerth.github.io/gpu-training-notebooks/demo/serving-console.html)
  — the full model. KV pool, tensor-parallel width, decode throughput, TTFT and cost per million
  tokens, with **every step of the arithmetic shown**, plus a roofline chart and triage for pasted
  vLLM log lines.

Each one claims to use the notebooks' equations, and CI enforces it: `tools/verify_console.py` and
`tools/verify_will_it_train.py` run
the notebook's Python and each page's JavaScript over thousands of configurations and requires them
to agree, catalogs included. `tools/check_loaded_params.py` builds all 29 models from their configs on the
meta device (no weights) and checks the catalog against what transformers actually instantiates: weights it
never loads (MTP heads, KV-shared K/V) cost no memory, and LoRA targets match the harness.

## Learn reinforcement learning from zero: `pocketrl`

[`pocketrl/`](pocketrl/) is a small RL framework that runs on a CPU, with tests, and it backs four notebooks
that go from a child's first slot machine to the 2026 research:

| | Notebook | You learn |
|---|---|---|
| 1 | [RL_101_Treats_And_Slot_Machines](RL_101_Treats_And_Slot_Machines.ipynb) | reward, explore vs exploit, the first policy gradient |
| 2 | [RL_102_Grid_Worlds_And_Values](RL_102_Grid_Worlds_And_Values.ipynb) | states, values, Bellman, planning vs learning, Q-learning |
| 3 | [RL_103_Deep_RL_CartPole](RL_103_Deep_RL_CartPole.ipynb) | neural networks: DQN, REINFORCE, A2C, PPO |
| 4 | [RL_PostTraining_Explained](RL_PostTraining_Explained.ipynb) | RL for LLMs: GRPO and every 2025 variant |
| 5 | [RL_Frontier_2026_Implemented](RL_Frontier_2026_Implemented.ipynb) | the latest papers, implemented, with honest verdicts |

```bash
pip install "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketrl"
```

```python
from pocketrl import llm
task, base = llm.DigitSum(), llm.sft(llm.DigitSum())
mine = llm.RECIPES["grpo"].but(adv="passk", eps_high=0.28, name="my recipe")   # a recipe is a set of bricks
llm.compare(task, base, ["grpo", "dapo", mine], steps=120)
```

Every animation also renders as a still image, so the notebooks read well on GitHub and run unchanged on Colab
and Kaggle.

## Make an LLM fast, from scratch: `pocketinfer`

[`pocketinfer/`](pocketinfer/) is a Llama-style model in ~250 lines of PyTorch that loads real SmolLM2 weights,
matches `transformers` bit for bit, and has every inference trick as a switch you can measure alone:

| | Notebook | You learn |
|---|---|---|
| 1 | [Inference_Lift_From_Scratch](Inference_Lift_From_Scratch.ipynb) | the roofline, then the ladder: KV cache → static cache → SDPA → 16-bit → int8 → int4 → `torch.compile`, profiled at every rung |
| 2 | [Speculative_Decoding_From_Scratch](Speculative_Decoding_From_Scratch.ipynb) | why it's exact (proof + 20,000-sample check), the speedup math, five drafters incl. Medusa heads and an EAGLE-style drafter trained in minutes |
| 3 | [Attention_Variants_Measured](Attention_Variants_Measured.ipynb) | attention sinks, sliding windows, top-k, MoBA/NSA block-sparse, KIVI KV quantization, MLA-style latent KV, all scored by perplexity |

```bash
pip install "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketinfer"
```

```python
from pocketinfer import perf, spec
for rung in perf.ladder("HuggingFaceTB/SmolLM2-360M-Instruct", prompt, bw=perf.bandwidth()):
    ...   # one optimization at a time: tok/s, ms/token, GB/token, % of the memory roofline
spec.bench(target, spec.PromptLookup(), prompt)   # speedup, acceptance rate, identical output
```

All three run on a laptop CPU (the numbers in them were measured on 4 cores) and re-measure on a free Colab T4.

## The learning path

### 1 · Start here (~30 min)

| Notebook | What you learn | Runs on |
|---|---|---|
| [Simple_MultiGPU_Training](Simple_MultiGPU_Training.ipynb) | The simplest possible distributed fine-tuning run | Kaggle 2×T4 |
| [Simple_MultiGPU_ActualTraining](Simple_MultiGPU_ActualTraining.ipynb) | Full-parameter training end-to-end, no LoRA | Kaggle 2×T4 |
| [Simple_MultiGPU_Benchmark](Simple_MultiGPU_Benchmark.ipynb) | 1 GPU vs 2 GPUs vs parallelism strategies, measured | Kaggle 2×T4 |

### 2 · Core fine-tuning

| Notebook | What you learn | Runs on |
|---|---|---|
| [LoRA_QLoRA_FineTuning](LoRA_QLoRA_FineTuning.ipynb) | LoRA vs QLoRA vs full fine-tuning, side by side | Kaggle 2×T4 |
| [**Will_It_Train_Measured**](Will_It_Train_Measured.ipynb) | Measure the perf ladder (naive → SDPA → fused CE → checkpointing → 8-bit Adam → packing → compile) and ~25 runs across current models on a real GPU, then **see them overlaid on the [Will it train?](https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html) page** | Colab T4 · Kaggle 2×T4 |
| [**Will_It_Train_Run**](Will_It_Train_Run.ipynb) | **Train the setup you picked on the page, for real**: paste its one-line config, *Run all*. TRL SFT / DPO / SimPO / KTO / GRPO / DAPO / RLOO with every page knob mapped to its TRL argument, checkpoints timed from the predicted speed, and automatic resume across free sessions (Drive on Colab, saved output on Kaggle) | Colab T4 · Kaggle 2×T4 |
| [Modern_Full_FineTuning_PostTraining](Modern_Full_FineTuning_PostTraining.ipynb) | Full-weight fine-tuning with the modern post-training stack | Kaggle 2×T4 |
| [Distributed_Training_DeepSpeed](Distributed_Training_DeepSpeed.ipynb) | DPO + LoRA accelerated by DeepSpeed and Ray | Kaggle 2×T4 |
| [Free_Distributed_SFT_DPO](Free_Distributed_SFT_DPO.ipynb) | The SFT → DPO pipeline entirely on free GPUs | Kaggle 2×T4 |
| [Colab_Pro_A100_Max_Training](Colab_Pro_A100_Max_Training.ipynb) | How big you can go on a single A100 40GB (7B) | Colab Pro A100 |

### 3 · Alignment

| Notebook | What you learn | Runs on |
|---|---|---|
| [PostTraining_Core_Understanding](PostTraining_Core_Understanding.ipynb) | Watch a raw LM become an assistant, stage by stage | Kaggle 2×T4 |
| [DPO_Training](DPO_Training.ipynb) | DPO from scratch — preferences without a reward model | Kaggle 2×T4 |
| [Simple_MultiGPU_DPO_RLHF](Simple_MultiGPU_DPO_RLHF.ipynb) | The full SFT → DPO → RLHF pipeline on a tiny model | Kaggle 2×T4 |
| [Simple_MultiGPU_Alignment_Showdown](Simple_MultiGPU_Alignment_Showdown.ipynb) | DPO vs KTO vs ORPO vs SimPO on the same data | Kaggle 2×T4 |
| [GRPO_Reasoning_Training](GRPO_Reasoning_Training.ipynb) | GRPO — teaching step-by-step reasoning with pure RL | Kaggle 2×T4 |
| [**RL_101_Treats_And_Slot_Machines**](RL_101_Treats_And_Slot_Machines.ipynb) | **Reinforcement learning from zero, at a child's level.** Five candy machines: explore vs exploit, greedy → ε-greedy → UCB → Thompson sampling (animated beliefs), and the gradient bandit, the smallest policy gradient and GRPO's ancestor. Why a baseline matters, shown by breaking it | CPU (no GPU) |
| [**RL_102_Grid_Worlds_And_Values**](RL_102_Grid_Worlds_And_Values.ipynb) | **States, values and the Bellman equation.** Value iteration animated sweep by sweep, policy iteration, discount and ice, Monte Carlo vs SARSA vs Q-learning, the cliff (safe vs greedy paths), and a key-and-door world that needs memory | CPU (no GPU) |
| [**RL_103_Deep_RL_CartPole**](RL_103_Deep_RL_CartPole.ipynb) | **From tables to neural networks.** DQN (and why it forgets), REINFORCE, baselines and A2C measured by gradient noise, then PPO with GAE, which balances the pole for the full 500 steps in about 30 s on a CPU | CPU (no GPU) |
| [**RL_PostTraining_Explained**](RL_PostTraining_Explained.ipynb) | **Every RL post-training algorithm, written from its formula and trained on one toy task in ~4 minutes on CPU:** REINFORCE, PPO, RLOO, GRPO, Dr. GRPO, DAPO, GSPO, CISPO, SAPO, REINFORCE++; DPO / KTO / SimPO / ORPO offline vs online; on-policy distillation; the train/inference mismatch (TIS, IcePop). Learning, entropy and wasted-group curves; the TRL setting for each | CPU (no GPU) |
| [**RL_Frontier_2026_Implemented**](RL_Frontier_2026_Implemented.ipynb) | **The 2025–26 RL research, implemented and tested honestly.** QAE, Pass@k training, Clip-Cov / KL-Cov, forking tokens, OAPL off-policy RL, IsoCompute rollout allocation, Goldilocks curricula, TTRL label-free RL and GiGPO agent credit, each with a ✅ / ➖ / ❌ verdict at toy scale, a method family tree, and your own recipe in one line | CPU (no GPU) |
| [**RL_Agent_Stays_Environment**](RL_Agent_Stays_Environment.ipynb) | **Train a tool-using agent to book the cheapest hotel or Airbnb with GRPO.** A verifiable environment (search, details, quotes, booking), reward-hacking tests, baseline → TRL `environment_factory` training → after, a live Gradio app, and replay in the [Stays Arena](https://sugeerth.github.io/gpu-training-notebooks/demo/stays-arena.html). Presets for T4 → A100 → H100 → 8×H100 | Colab T4 · Kaggle · A100 / H100 |
| [**Agent_Lightning_Stays_GPU**](Agent_Lightning_Stays_GPU.ipynb) | **The same booking agent, trained with Microsoft's [Agent Lightning](https://github.com/microsoft/agent-lightning).** The agent stays a plain tool loop behind an OpenAI-style endpoint; Agent Lightning's gateway records each call with its token ids, the controller runs one agent process per task, and verl does GRPO. Adapted to a free T4 (fp16 vLLM, fp32 training, SDPA attention); a CPU test checks the whole loop with a scripted model | GPU only: Colab T4 · Kaggle · A100 / L4 / H100 |
| [**Nemotron_RL_Recipe**](Nemotron_RL_Recipe.ipynb) | **NVIDIA's Nemotron 3 RL recipe, rebuilt trick by trick** (leave-one-out baseline, clip-higher, token-level loss, masked IS, overlong filtering, ProRL reference resets), a real ProRL-trained model vs its base with pass@k on a free T4, NVIDIA's workplace-assistant RL data, and which RL benchmarks to report | CPU + Colab T4 |

### 4 · Evaluation

| Notebook | What you learn | Runs on |
|---|---|---|
| [LLM_as_Judge_Evaluation](LLM_as_Judge_Evaluation.ipynb) | Score model outputs with a judge LLM, self-contained | Kaggle 2×T4 |
| [Multi_Trace_Agent_Evaluation](Multi_Trace_Agent_Evaluation.ipynb) | Evaluate agent reasoning across multiple traces, with retries | Kaggle 2×T4 |

### 5 · Beyond text

| Notebook | What you learn | Runs on |
|---|---|---|
| [Simple_MultiGPU_Multimodal](Simple_MultiGPU_Multimodal.ipynb) | Fine-tune a vision-language model on image+text | Kaggle 2×T4 |
| [Multimodal_LoRA_QLoRA_DPO](Multimodal_LoRA_QLoRA_DPO.ipynb) | One VLM fine-tuned three ways: LoRA, QLoRA, DPO | Kaggle 2×T4 |
| [Simple_MultiGPU_Diffusion](Simple_MultiGPU_Diffusion.ipynb) | Teach Stable Diffusion a new concept with LoRA | Kaggle 2×T4 |
| [Simple_MultiGPU_ImageClassification](Simple_MultiGPU_ImageClassification.ipynb) | Vision Transformer classification, distributed | Kaggle 2×T4 |
| [Simple_MultiGPU_Audio](Simple_MultiGPU_Audio.ipynb) | Fine-tune Whisper for speech recognition | Kaggle 2×T4 |

### 6 · The bridge: from a fine-tune to production

You trained something in sections 1–5. This is how it reaches users — with a **gate at every
stage**, because merging, quantizing and templating can each degrade quality silently.

| Notebook | What you learn | Runs on |
|---|---|---|
| [**From_FineTune_To_Production**](From_FineTune_To_Production.ipynb) | The artifact contract, merge-vs-adapter, a **quality regression gate** built before you optimize, quantize-then-re-gate, a serving config derived from capacity math, the SLO gate at N−1, and rollback triggers | CPU ✨ |

Also available as a script that exits non-zero on any failed gate — usable as a release gate in CI:

```
python tools/e2e_pipeline.py --dry-run    # exercise the gates, no GPU needed
python tools/e2e_pipeline.py              # the real thing on a GPU box
```

### 7 · The serving track (23 notebooks)

You trained it — now serve it. This track builds the modern serving stack from first principles to
the 2025 frontier: every mechanism is **measured**, **visualized**, or **simulated**, never asserted.
**18 of the 23 need no GPU at all** — they run on Colab's free CPU runtime.

New here? Open **[The Serving Playbook](The_Serving_Playbook.ipynb)** first: it turns a symptom
into a diagnosis and points you at the one notebook that fixes it.

**Start here** — the front door to the whole track:

| Notebook | What you learn | Runs on |
|---|---|---|
| [**The_Serving_Playbook**](The_Serving_Playbook.ipynb) | **Paste your metrics, get a diagnosis**, a risk-budgeted ordered plan, and a pointer to the exact notebook that fixes it — plus a self-test asserting the track's shared physics | CPU ✨ |

**Understand the machine** — what a serving engine is and why it's built that way:

| Notebook | What you learn | Runs on |
|---|---|---|
| [Serving_Fundamentals_KV_Cache_Batching](Serving_Fundamentals_KV_Cache_Batching.ipynb) | KV cache math, prefill vs decode, TTFT/TPOT, continuous batching — measured | Colab T4 |
| [vLLM_High_Throughput_Serving](vLLM_High_Throughput_Serving.ipynb) | PagedAttention, prefix caching, and a real OpenAI-compatible server under load | Colab T4 |
| [Serving_Internals_Visualized_D3](Serving_Internals_Visualized_D3.ipynb) | **Interactive D3**: KV explorer, animated batching, block pool, speculation strip | CPU ✨ |

**Make it faster** — the three optimizations that matter most:

| Notebook | What you learn | Runs on |
|---|---|---|
| [Quantized_Serving_Showdown](Quantized_Serving_Showdown.ipynb) | FP16 vs AWQ vs GPTQ vs NF4: memory, speed, accuracy, benchmarked head-to-head | Colab T4 |
| [Speculative_Decoding_Advanced_Serving](Speculative_Decoding_Advanced_Serving.ipynb) | Speculative + prompt-lookup decoding, EAGLE/MTP, and the disaggregation frontier | Colab T4 |
| [Structured_Output_Guided_Decoding](Structured_Output_Guided_Decoding.ipynb) | Build a token-masking FSM from scratch; make invalid JSON unrepresentable | CPU ✨ |

**Run it in production** — the parts nobody teaches:

| Notebook | What you learn | Runs on |
|---|---|---|
| [Serving_Logs_Observability](Serving_Logs_Observability.ipynb) | **Read vLLM's logs line by line**; percentiles from histogram buckets; an animated incident | CPU ✨ |
| [Serving_Benchmark_Capacity_Planning](Serving_Benchmark_Capacity_Planning.ipynb) | Open-loop load testing, the latency knee, goodput, and $ per million tokens | CPU ✨ |
| [Distributed_MultiReplica_Serving](Distributed_MultiReplica_Serving.ipynb) | TP vs replicas, the communication tax, and prefix-aware routing | CPU ✨ |
| [MultiLoRA_Serving_At_Scale](MultiLoRA_Serving_At_Scale.ipynb) | 50 tenants on one GPU — batched multi-LoRA, `max_loras`, and the economics | CPU ✨ |

**Pick the hardware** — the same model behaves differently on every GPU, across both vendors:

| Notebook | What you learn | Runs on |
|---|---|---|
| [Hardware_Roofline_NVIDIA_vs_AMD](Hardware_Roofline_NVIDIA_vs_AMD.ipynb) | The roofline derived for LLM inference: the batch size where decode stops being memory-bound, why VRAM decides your topology, and a **portable CUDA/ROCm microbenchmark** | CPU ✨ |
| [Portable_Kernels_Precision_Matrix](Portable_Kernels_Precision_Matrix.ipynb) | CUDA vs HIP vs Triton, the **precision × architecture support matrix**, and one Triton kernel that runs on both vendors | CPU ✨ |
| [Serving_WhatIf_Console](Serving_WhatIf_Console.ipynb) | Every equation consolidated into an **interactive what-if console**, with tornado sensitivity, a Pareto frontier, and honest error bars | CPU ✨ |

**Handle the hard workloads** — where the standard recipe stops working:

| Notebook | What you learn | Runs on |
|---|---|---|
| [LongContext_KV_Compression_Serving](LongContext_KV_Compression_Serving.ipynb) | The KV wall at 128k+, sliding-window/hybrid/MLA architectures, FP8 KV, and an **eviction simulator** (attention sinks, heavy hitters) that shows what each policy throws away | CPU ✨ |
| [MoE_Serving_Expert_Parallelism](MoE_Serving_Expert_Parallelism.ipynb) | Total vs active params, why **MoE decode is *more* memory-bound** than dense, all-to-all traffic, and the routing-imbalance straggler that sets your step time | CPU ✨ |
| [RAG_Agent_Serving_Patterns](RAG_Agent_Serving_Patterns.ipynb) | Quadratic agent prefill, the **prompt-layout rule** that decides your hit rate, the cache hierarchy, cascades, and semantic caching's sharp edge | CPU ✨ |
| [Production_Hardening_Reliability](Production_Hardening_Reliability.ipynb) | The **cancellation leak**, bounded queues vs 429s, per-tenant fairness, graceful drain, a failure taxonomy, and a **chaos drill** | CPU ✨ |

**Vision-language models** — where the text-only assumptions break:

| Notebook | What you learn | Runs on |
|---|---|---|
| [VLM_Serving_Token_Explosion](VLM_Serving_Token_Explosion.ipynb) | One image is 500–7,000 tokens. Image→token math for LLaVA/Qwen2-VL/InternVL, the **four-phase pipeline** (including the CPU stage no GPU metric shows), why variable image sizes wreck batching, and `max_pixels` as the master dial | CPU ✨ |
| [VLM_Optimization_Techniques](VLM_Optimization_Techniques.ipynb) | Embedding + prefix caching and the hash-stability trap, **where** visual token pruning happens (and whether it frees KV), adaptive resolution routing, why the ViT stays fp16 while the LLM goes int4, video frame sampling, and which of these **fight each other** | CPU ✨ |

**Zoom all the way in, then all the way out** — the notebooks that make the rest cohere:

| Notebook | What you learn | Runs on |
|---|---|---|
| [Anatomy_Of_A_Decode_Step](Anatomy_Of_A_Decode_Step.ipynb) | Where the milliseconds actually go in **one decode step** — GEMMs, attention, sampling, launch overhead — an interactive budget you can re-proportion, a map of **which optimization cuts which slice**, and a portable CUDA/ROCm profiler | CPU ✨ |
| [Attention_Kernels_From_Scratch](Attention_Kernels_From_Scratch.ipynb) | **Implement FlashAttention in NumPy and verify it to machine precision.** Online softmax from the running-max identity, tiling and the IO argument, FlashDecoding's split-K for batch-1 long context, PagedAttention as a one-line change to the loop, and why FA-3's speed is Hopper-specific even though the algorithm is not | CPU ✨ |
| [Inference_Lift_From_Scratch](Inference_Lift_From_Scratch.ipynb) | **Make a real LLM ~15× faster and measure every step.** A from-scratch Llama on real SmolLM2 weights (bit-exact vs transformers), the roofline measured on your hardware, then KV cache → SDPA → 16-bit → int8/int4 kernels → `torch.compile`, each profiled | ✨ CPU or T4 |
| [Speculative_Decoding_From_Scratch](Speculative_Decoding_From_Scratch.ipynb) | **Guess cheaply, check in one pass, keep the exact output.** The acceptance rule and its proof, E = (1−αᵏ⁺¹)/(1−α), and five drafters measured on six tasks, incl. Medusa heads and an EAGLE-style drafter trained here | ✨ CPU or T4 |
| [Attention_Variants_Measured](Attention_Variants_Measured.ipynb) | **The KV cache is the new bottleneck.** Attention sinks, windows, top-k, block-sparse (MoBA/NSA), KIVI KV quantization and MLA-style latent KV on a real model, scored by perplexity | ✨ CPU or T4 |
| [The_Optimization_Stack](The_Optimization_Stack.ipynb) | **Why gains don't multiply.** A *computed* interaction matrix (which optimizations fight, which unlock each other), bottleneck migration as you stack, the waterfall vs the brochure, and a search for the best stack under an accuracy-risk and effort budget | CPU ✨ |

> ✨ = no GPU required. The GPU-only sections in these notebooks are gated and skip cleanly on CPU.
> The hardware notebooks cover **T4 → B200** and **MI210 → MI355X**, and their GPU cells run on
> **CUDA *or* ROCm** unchanged.

## Running and verifying the notebooks

**One line to execute the GPU notebooks on Colab.** Open any Colab notebook, set
*Runtime → Change runtime type → T4 GPU*, and paste:

```python
!git clone -q https://github.com/sugeerth/gpu-training-notebooks.git && cd gpu-training-notebooks && pip install -q nbclient nbformat ipykernel && python tools/run_notebooks.py --set gpu
```

It executes every GPU-dependent notebook headlessly and writes `notebook_run_report.md`
(plus `.json`) containing per-notebook pass/fail, timings, the failing cell and traceback for
anything broken, and the measured output of every cell — ready to paste into an issue or PR.

```
python tools/run_notebooks.py --set gpu        # the 7 notebooks with live-GPU sections
python tools/run_notebooks.py --set cpu        # the 22 that need no GPU
python tools/run_notebooks.py --only vLLM_High_Throughput_Serving.ipynb
python tools/run_notebooks.py --keep-going     # report every failing cell, not just the first
python tools/run_notebooks.py --skip-installs  # deps already provisioned
```

The rest of the self-checks, all of which run in CI:

```
python tools/validate_notebooks.py   # nbformat, cell syntax, the nav chain, every link
python tools/audit_consistency.py    # constants shared by 2+ notebooks must agree
python tools/verify_console.py       # demo/ console must reproduce the notebook's model exactly
python -m pytest pocketrl/tests -q   # the RL framework
python tools/test_playground.py      # the RL Playground's JS must match pocketrl
python tools/test_agl_stays.py      # Agent Lightning server + controller + StaysAgent, scripted model (Python 3.12+)
python -m pytest pocketinfer/tests -q   # the inference engine: exact caches, exact speculative decoding
python tools/test_inference_lift.py  # the Inference Lift page's JS must match pocketinfer
python tools/e2e_pipeline.py --dry-run   # the train->serve gates, no GPU needed
```

Notebooks that deliberately refuse to run without a GPU are reported as **⏭️ needs GPU**, not as
failures — so a CPU run still tells you something useful.

**Static checks** (no execution, no GPU, no network) — nbformat validity, Python syntax of every
cell, nav-chain integrity, and link resolution:

```
python tools/validate_notebooks.py
```

Both run automatically on every push via
[`.github/workflows/validate-notebooks.yml`](.github/workflows/validate-notebooks.yml).

## Field notes (the mistakes these notebooks already made for you)

- **Keep every line of code in notebook cells.** Kaggle kernels cannot import local `.py` files —
  anything that matters is inlined, which is why the notebooks are self-contained.
- **Launch with `accelerate launch`, not `notebook_launcher`.** `notebook_launcher` forks after
  CUDA is initialized and dies with cryptic CUDA re-init errors on Kaggle — 11 of these notebooks
  use the `accelerate launch` pattern instead, none use `notebook_launcher`.

## Support files

`dpo_train.py` + `dpo_results.json` — a standalone-script variant of the DPO run and its saved
metrics, referenced by [PostTraining_Core_Understanding](PostTraining_Core_Understanding.ipynb).
`requirements.txt` covers local runs; on Kaggle/Colab each notebook installs what it needs in its
first cell.
