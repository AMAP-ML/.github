<h1 align="center">DreamX</h1>
<p align="center"><b>AMAP Spatial Intelligence Models & Systems</b></p>

<p align="center">Understand · Predict · Simulate · Create · Plan · Act in the real world.</p>

<p align="center">
  <a href="https://github.com/AMAP-ML"><img src="https://img.shields.io/github/followers/AMAP-ML?label=Follow%20AMAP-ML&style=social" alt="Follow AMAP-ML"></a>
  <a href="https://github.com/AMAP-ML?tab=repositories"><img src="https://img.shields.io/badge/Explore-Open--source%20projects-1677ff" alt="Explore projects"></a>
  <a href="mailto:cxxgtxy@gmail.com"><img src="https://img.shields.io/badge/Join%20DreamX-Intern%20%2F%20Full--time-00a870" alt="Join DreamX"></a>
</p>

<p align="center">
  DreamX is the spatial intelligence portfolio of <a href="https://amap.com/">Alibaba AMAP</a>, built and released by the <b>DreamX team</b> through <a href="https://github.com/AMAP-ML">AMAP-ML</a>.<br/>
  We connect research, production systems, and real-world deployment across maps, mobility, local services, digital content, and interactive worlds.<br/>
  The team releases open-source projects, benchmarks, and publications at <b>ICLR, CVPR, ECCV, ACL, AAAI, SIGGRAPH, SIGGRAPH Asia, IJCV, IEEE TMM, ICCV, ICML, NeurIPS, KDD, CIKM, EMNLP, ACM MM,</b> and <b>WWW</b>.
</p>

<p align="center">
  <a href="#flagship-releases">Flagship releases</a> · <a href="#research-directions">Research directions</a> · <a href="#recent-updates">Recent updates</a> · <a href="#project-map">All projects</a> · <a href="#collaborate-with-us">Collaborate with us</a>
</p>

---

## At a glance

<p align="center"><b>40+</b> open-source projects &nbsp;·&nbsp; <b>67</b> papers at major venues in 2026 &nbsp;·&nbsp; <b>3</b> core problems &nbsp;·&nbsp; <b>6</b> DreamX model and system families</p>

| Understand & Predict | Generate & Simulate | Plan & Act |
|:--|:--|:--|
| Maps, mobility, places, intent, and urban dynamics | World models, media, scenes, and digital assets | Agents, tool use, decision-making, and embodied systems |
| **DreamX-Predictor · DreamX-REC** | **DreamX-World · DreamX-Creator** | **DreamX-Agent · DreamX-Phi** |

---

## Flagship releases

| Project | What it brings to spatial intelligence | Links |
|:--|:--|:--|
| **DreamX-Creator 1.0** | Native joint audio-video generation with an open 7B model and an autoregressive one-step 2K refiner. | [Code](https://github.com/AMAP-ML/DreamX-Creator) · [Report](https://arxiv.org/abs/2608.31106) · [Models](https://huggingface.co/GD-ML/DreamX-Creator) |
| **DreamX-World 1.0** | Interactive, long-horizon world simulation with an open 5B model. | [Code](https://github.com/AMAP-ML/DreamX-World) · [Report](https://arxiv.org/abs/2606.16993) |
| **DreamX-Phi 1.0** | Geometry-aware, action-conditioned video world modeling for robotic manipulation. | [Code](https://github.com/AMAP-ML/DreamX-Phi) · [Paper](https://arxiv.org/abs/2608.13489) |
| **DreamX-Agent: LongHorizon-Harness** | Durable task state and independent verification for reliable computer-use agents. | [Code](https://github.com/AMAP-ML/LongHorizon-Harness) · [Paper](https://arxiv.org/abs/2608.01964) |
| **MobilityBench** | Real-world benchmark for route-planning agents in AMAP-native mobility scenarios. | [Code](https://github.com/AMAP-ML/MobilityBench) |
| **DreamX-Agent: SkillClaw** | Evolves reusable agent skills from real interaction traces. | [Code](https://github.com/AMAP-ML/SkillClaw) |
| **FluxText** | Controllable scene-text editing for practical visual-asset creation, accepted by IEEE TMM. | [Code](https://github.com/AMAP-ML/FluxText) · [Paper](https://arxiv.org/abs/2505.03329) |

<p align="right"><a href="#project-map">Browse the complete project map →</a></p>

---

## Research directions

### A shared mission: spatial intelligence

We build AI that understands the real world and its change over space and time, predicts what comes next, generates and simulates digital counterparts, plans toward human goals, and acts through products and embodied systems.

For AMAP, this closes a learning-and-deployment loop across maps, routes, places, mobility, urban environments, local services, digital content, and physical action.

| Direction | DreamX families | Representative work |
|:--|:--|:--|
| **Understand and predict the world** | DreamX-Predictor · DreamX-REC | [Thinking-with-Map](https://github.com/AMAP-ML/Thinking-with-Map), [SocioReasoner](https://github.com/AMAP-ML/SocioReasoner), [MobilityBench](https://github.com/AMAP-ML/MobilityBench) |
| **Generate and simulate the world** | DreamX-World · DreamX-Creator | [FluxText](https://github.com/AMAP-ML/FluxText), [DreamX-World](https://github.com/AMAP-ML/DreamX-World), [Code2World](https://github.com/AMAP-ML/Code2World) |
| **Plan and act in the world** | DreamX-Agent · DreamX-Phi | [DreamX-Agent: SkillClaw](https://github.com/AMAP-ML/SkillClaw), [DreamX-Agent: LongHorizon-Harness](https://github.com/AMAP-ML/LongHorizon-Harness), [Tree-GRPO](https://github.com/AMAP-ML/Tree-GRPO) |

### One foundation, six families

All DreamX families share spatial data and knowledge, multimodal foundation models, spatiotemporal and world modeling, agent and reinforcement-learning methods, generative modeling, plus scalable infrastructure and evaluation.

| Family | Role |
|:--|:--|
| **DreamX-Predictor** | Models the evolution of traffic, mobility, demand, supply, and urban conditions. |
| **DreamX-World** | Learns controllable, persistent, physically grounded, interactive world models. |
| **DreamX-Agent** | Uses tools, maintains long-horizon task state, and completes computer-use, map, mobility, and local-service workflows. |
| **DreamX-Phi** | Connects perception, reasoning, decision-making, and physical action. |
| **DreamX-REC** | Matches intent with places, content, routes, and services under real-world constraints. |
| **DreamX-Creator** | Generates and edits map assets, local-service content, images, videos, 3D scenes, and spatial media. |

---

## Recent updates

- **2026.12.18** — Ten papers from the DreamX team have been accepted to [ICLR 2027](https://iclr.cc/Conferences/2027).
- **2026.12.03** — Three papers from the DreamX team have been accepted to [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/).
- **2026.09.26** — The DreamX team has 14 papers accepted to NeurIPS 2026: 3 in the Evaluations & Datasets (E&D) Track and 11 in the Main Track, including one Spotlight.
- **2026.09.03** — [DreamX-Creator 1.0](https://github.com/AMAP-ML/DreamX-Creator) open-sources model weights and inference code for a 7B native joint audio-video generator and an autoregressive one-step 2K refiner, enabling synchronized generation of video, speech, sound effects, and ambience. [Report](https://arxiv.org/abs/2608.31106) · [Models](https://huggingface.co/GD-ML/DreamX-Creator)
- **2026.08.21** — The DreamX team has 3 papers accepted to EMNLP 2026, advancing multimodal continual learning, self-evolving agents, and language-model reasoning.
- **2026.08.13** — [DreamX-Phi 1.0](https://github.com/AMAP-ML/DreamX-Phi) launches a geometry-aware, action-conditioned video world model for robotic manipulation, leading WorldArena 2.0 Track 1 in the August 12 leaderboard snapshot. [Paper](https://arxiv.org/abs/2608.13489)
- **2026.08.03** — [DreamX-Agent: LongHorizon-Harness](https://github.com/AMAP-ML/LongHorizon-Harness) introduces a Manage–Execute–Audit loop for durable, verified computer-use progress. [Paper](https://arxiv.org/abs/2608.01964)
- **2026.07.20** — [OmniDance](https://arxiv.org/abs/2606.30019) is selected as an ECCV 2026 Oral, advancing large-scale multimodal dance-video generation from text, image, and music.
- **2026.06.18** — Five DreamX papers are accepted to ECCV 2026, spanning spatial intelligence, generative modeling, and multimodal AI.
- **2026.06.15** — [DreamX-World](https://github.com/AMAP-ML/DreamX-World) releases its 1.0 technical report and the DreamX-World-5B model for one-minute interactive world generation. [Report](https://arxiv.org/abs/2606.16993)

<details>
<summary><b>Earlier updates</b></summary>

- **2026.07.20** — The DreamX team adds four publications across SCALAR++ (IJCV), [Evaluation-Verification Reward](https://arxiv.org/abs/2607.29025) (SIGGRAPH Asia 2026), [MAR-GRPO](https://arxiv.org/abs/2604.06966), and [Peak-End-Net](https://arxiv.org/abs/2607.13941) (ACM MM 2026).
- **2026.05.18** — [MobilityBench](https://github.com/AMAP-ML/MobilityBench) is accepted to KDD 2026 as an Oral paper.
- **2026.05.12** — [CoEvolve](https://github.com/AMAP-ML/CoEvolve) and [Thinking-with-Map](https://github.com/AMAP-ML/Thinking-with-Map) release work on agent evolution and map-augmented reasoning (ACL 2026).
- **2026.05.01** — [UniMRG](https://github.com/Sugewud/UniMRG), *Train-Free Infinite-Frame Generation*, *D-Evo*, and *EEPO* are accepted to ICML 2026.
- **2026.04.22** — [DCW](https://github.com/AMAP-ML/DCW) and [EMF](https://github.com/AMAP-ML/EMF) are accepted to CVPR 2026.
- **2026.04.01** — [MACE-Dance](https://github.com/AMAP-ML/MACE-Dance) releases a music-driven dance-video generation framework (SIGGRAPH 2026).
- **2026.03.23** — [Omni-WorldBench](https://github.com/AMAP-ML/Omni-WorldBench), [AutoDrive-R2](https://github.com/AMAP-ML/AutoDrive-R2), [Video-STAR](https://github.com/AMAP-ML/Video-STAR), and [RL3DEdit](https://github.com/AMAP-ML/RL3DEdit) release work across world modeling, driving, video understanding, and 3D editing.
</details>

---

## Project map

<details open>
<summary><b>Understand and predict the world</b></summary>

| Repository | Contribution | Venue |
|:--|:--|:--|
| [MobilityBench](https://github.com/AMAP-ML/MobilityBench) | Route-planning agent evaluation in real-world mobility scenarios. | KDD 2026 Oral |
| [Thinking-with-Map](https://github.com/AMAP-ML/Thinking-with-Map) | Map-augmented geolocalization agent trained with reinforcement learning. | ACL 2026 Findings |
| [SocioReasoner](https://github.com/AMAP-ML/SocioReasoner) | Vision-language reasoning for urban socio-semantic segmentation. | ICLR 2026 |
| [DSFNet](https://github.com/AMAP-ML/DSFNet) | Multi-scenario route ranking with a public industrial driving-route dataset and AMAP deployment. | WWW 2025 |
| [GenMRP](https://arxiv.org/abs/2602.04174) | Generative multi-route planning for efficient, personalized, real-time industrial navigation. | CIKM 2026 |
| [IntSR](https://arxiv.org/abs/2509.21179) | Integrated generative modeling for search and recommendation across AMAP scenarios. | CIKM 2026 |
| [IntTravel](https://github.com/AMAP-ML/IntTravel) | Real-world dataset and generative framework for integrated multi-task travel recommendation. | arXiv 2026 |
| [FE2E](https://github.com/AMAP-ML/FE2E) | Image-editing priors for dense geometry estimation. | CVPR 2026 |
| [UniVG-R1](https://github.com/AMAP-ML/UniVG-R1) | Reasoning-guided universal visual grounding with reinforcement learning. | arXiv 2025 |
| [Taming-Hallucinations](https://github.com/AMAP-ML/Taming-Hallucinations) | Counterfactual video generation for reducing MLLM video hallucinations. | — |
</details>

<details>
<summary><b>Generate and simulate the world</b></summary>

| Repository | Contribution | Venue |
|:--|:--|:--|
| [DreamX-Creator 1.0](https://github.com/AMAP-ML/DreamX-Creator) | Open native joint audio-video generation and autoregressive one-step 2K refinement. | arXiv 2026 |
| [DreamX-World 1.0](https://github.com/AMAP-ML/DreamX-World) | General-purpose world model for interactive world simulation. | — |
| [Code2World](https://github.com/AMAP-ML/Code2World) | GUI world model via renderable code generation. | — |
| [FluxText](https://github.com/AMAP-ML/FluxText) | Diffusion transformer baseline for scene-text editing. | IEEE TMM 2026 |
| [OmniDance](https://github.com/AMAP-ML/OmniDance) | Multimodal dance-video generation from text, image, and music. | ECCV 2026 Oral |
| [SCALAR / SCALAR++](https://github.com/zengjianhao/SCALAR) | Efficient controllable generation through scale-wise visual autoregressive learning. | AAAI 2026 / IJCV |
| [MAR-GRPO](https://github.com/AMAP-ML/mar-grpo) | Stabilized RL for autoregressive-diffusion image generation. | ACM MM 2026 |
| [RL3DEdit](https://github.com/AMAP-ML/RL3DEdit) | Geometry-guided RL for multi-view-consistent 3D scene editing. | ECCV 2026 |
| [MACE-Dance](https://github.com/AMAP-ML/MACE-Dance) | Motion–appearance cascaded generation for music-driven dance video. | SIGGRAPH 2026 |
| [Omni-Effects](https://github.com/AMAP-ML/Omni-Effects) | Prompt-guided, spatially controllable composite visual-effects generation. | AAAI 2026 |
| [S2-Guidance](https://github.com/AMAP-ML/S2-Guidance) | Training-free stochastic self-guidance for diffusion models. | ICLR 2026 |
| [EPG](https://github.com/AMAP-ML/EPG) | Pixel-space generative modeling via self-supervised pre-training. | ICLR 2026 |
| [USP](https://github.com/AMAP-ML/USP) | Unified self-supervised pretraining in VAE space for diffusion models. | ICCV 2025 |
| [EMF](https://github.com/AMAP-ML/EMF) | Text-conditioned one-step image generation. | CVPR 2026 |
| [DCW](https://github.com/AMAP-ML/DCW) | Differential correction for SNR-t bias in diffusion probabilistic models. | CVPR 2026 |
| [NarrLV](https://github.com/AMAP-ML/NarrLV) | Narrative-centric evaluation for long-video generation models. | ICLR 2026 |
| [ImagerySearch](https://github.com/AMAP-ML/ImagerySearch) | Adaptive test-time search for video generation. | AAAI 2026 |
| [Eevee](https://github.com/AMAP-ML/Eevee) | High-resolution benchmark for video-based virtual try-on. | CVPR 2026 Findings |
| [VMBench](https://github.com/AMAP-ML/VMBench) | Perception-aligned benchmark for video motion generation. | ICCV 2025 |
</details>

<details>
<summary><b>Plan and act in the world</b></summary>

#### DreamX-Agent

| Repository | Contribution | Venue |
|:--|:--|:--|
| [DreamX-Agent: LongHorizon-Harness](https://github.com/AMAP-ML/LongHorizon-Harness) | Verified long-horizon computer use through durable task state and Manage–Execute–Audit loops. | arXiv 2026 |
| [DreamX-Agent: SkillClaw](https://github.com/AMAP-ML/SkillClaw) | Agentic evolver for collective skill-library improvement. | — |
| [Tree-GRPO](https://github.com/AMAP-ML/Tree-GRPO) | Tree-search rollouts for LLM-agent reinforcement learning. | ICLR 2026 |
| [CoEvolve](https://github.com/AMAP-ML/CoEvolve) | Agent–data mutual evolution for training LLM agents. | ACL 2026 |
| [Role-Agent](https://github.com/AMAP-ML/roleagent) | Dual-role evolution that trains an LLM as both an agent and an environment model. | EMNLP 2026 |
| [Video-STAR](https://github.com/AMAP-ML/Video-STAR) | Tool-using RL for open-vocabulary action recognition. | ICLR 2026 |
| [GPG](https://github.com/AMAP-ML/GPG) | Simple and strong group policy-gradient baseline for model reasoning. | ICLR 2026 |
| [MathForge](https://github.com/AMAP-ML/MathForge) | Difficulty-aware GRPO and multi-aspect reformulation for math reasoning. | ICLR 2026 |

#### DreamX-Phi

| Repository | Contribution | Venue |
|:--|:--|:--|
| [DreamX-Phi 1.0](https://github.com/AMAP-ML/DreamX-Phi) | Geometry-aware, action-conditioned video world modeling for bimanual robotic manipulation. | arXiv 2026 |
| [AutoDrive-R2](https://github.com/AMAP-ML/AutoDrive-R2) | Reasoning and self-reflection for VLA models in autonomous driving. | ICLR 2026 |
</details>

<details>
<summary><b>Shared foundations and evaluation</b></summary>

| Repository | Contribution | Venue |
|:--|:--|:--|
| [SpatialGenEval](https://github.com/AMAP-ML/SpatialGenEval) | Spatial-intelligence evaluation for text-to-image models. | ICLR 2026 |
| [Omni-WorldBench](https://github.com/AMAP-ML/Omni-WorldBench) | Benchmark for interactive response capabilities of world models. | arXiv 2026 |
| [RealQA](https://github.com/AMAP-ML/RealQA) | Realistic image-quality and aesthetic scoring with multimodal LLMs. | — |
| [M2Note](https://arxiv.org/abs/2607.00685) | Training-free continual evolution for vision-language models through an editable mistake notebook. | EMNLP 2026 |
| [Peak-End-Net](https://github.com/AMAP-ML/Peak-End-Net) | Peak-end-rule-inspired framework for generalizable video aesthetic assessment. | ACM MM 2026 |
| [Evaluation-Verification Reward](https://arxiv.org/abs/2607.29025) | Fine-grained reward modeling for consistent multi-reference image editing. | SIGGRAPH Asia 2026 |
| [FASA](https://github.com/AMAP-ML/FASA-ICLR2026) | Frequency-aware sparse attention for efficient sparse decoding. | ICLR 2026 |
</details>

---

## Collaborate with us

We welcome research interns, full-time researchers, AI engineers, and academic collaborators working on spatial intelligence, LLM agents, reinforcement learning, world models, multimodal learning, embodied AI, recommendation, and generative AI.

Please send your CV, representative work, and research interests to [cxxgtxy@gmail.com](mailto:cxxgtxy@gmail.com). You can also visit our [organization page](https://github.com/AMAP-ML) or [team homepage](https://cxxgtxy.github.io).
