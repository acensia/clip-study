# CLIP: Learning Transferable Visual Models From Natural Language Supervision
## Paper Review Presentation

**Authors:** Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, et al.
**Affiliation:** OpenAI (2021, ICML)
**arXiv:** 2103.00020

---

## Slide 1: Motivation — Why CLIP?

### The Problem with Traditional Computer Vision
- Standard CV models are trained on **fixed sets of categories** (e.g., ImageNet's 1000 classes)
- Every new task requires **expensive labeled datasets** and retraining
- Models learn narrow representations that don't generalize well across domains

### Inspiration from NLP
- GPT-2/GPT-3 showed that language models can perform **zero-shot transfer** to new tasks
- Key insight: **Natural language** is a more flexible supervision signal than categorical labels
- A single text description like "a photo of a dog" carries richer information than a label index

### Core Question
> Can we learn visual representations from **natural language supervision** that transfer to arbitrary visual tasks — without any task-specific training?

---

## Slide 2: Background — Contrastive Learning

### What is Contrastive Learning?
- A self-supervised learning paradigm: learn representations by **comparing** examples
- **Positive pairs**: samples that should be similar (e.g., two augmentations of the same image)
- **Negative pairs**: samples that should be different (e.g., different images)
- Objective: pull positives together, push negatives apart in embedding space

### SimCLR (Chen et al., 2020) — Foundation of the Paradigm
> *Reference: `ref/SimCLR - A Simple Framework for Contrastive Learning of Visual Representations (Chen 2020).pdf`*

- Demonstrated that contrastive learning can match supervised performance on ImageNet
- **Key ingredients identified:**
  1. Strong data augmentations (crop, color jitter, blur)
  2. Nonlinear projection head (MLP) between encoder and loss
  3. Large batch sizes (up to 8192) for more negative pairs
- **Loss function:** NT-Xent (Normalized Temperature-scaled Cross-Entropy)
  - For a positive pair (i, j) in a batch of N pairs:
  - `L = -log( exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) )`
- **Result:** 76.5% top-1 on ImageNet with linear evaluation (matching supervised ResNet-50)
- **Relevance to CLIP:** Established that contrastive objectives are powerful for visual representation learning. CLIP extends this from image-image pairs to **image-text pairs**.

---

## Slide 3: Background — From Images to Image-Text Pairs

### ConVIRT (Zhang et al., 2020) — CLIP's Direct Predecessor
> *Reference: `ref/ConVIRT - Contrastive Learning of Medical Visual Representations (Zhang 2020).pdf`*

- Applied contrastive learning to **paired images and text** (X-ray + radiology report)
- **Dual-encoder architecture:** separate image encoder and text encoder
- **Bidirectional contrastive loss:** align image ↔ text in shared embedding space
- Matched ImageNet-pretrained models on medical tasks using only **10% labeled data**
- **Key insight:** Text provides rich, natural supervision without manual labeling

### Visual N-Grams (Li et al., 2017) — The First Attempt at Zero-Shot
> *Reference: `ref/Visual N-Grams - Learning Visual Representations from Textual Annotations (Li 2017).pdf`*

- First demonstration of **zero-shot image classification** from web data
- Trained CNNs to predict text n-grams associated with images
- Used a **predictive** objective (predict text from image) rather than contrastive
- Enabled recognition across tens of thousands of classes
- **Limitation:** Performance was far below supervised models (CLIP achieves **7x** higher ImageNet accuracy)

### The Evolution
```
SimCLR (image↔image contrastive)
    ↓ extend to text
ConVIRT (image↔text contrastive, small scale)
    ↓ scale massively
CLIP (image↔text contrastive, 400M pairs, zero-shot transfer)
```

---

## Slide 4: Background — Image Encoder Architectures

### ResNet (He et al., 2015) — The CNN Backbone
> *Reference: `ref/ResNet - Deep Residual Learning for Image Recognition (He 2015).pdf`*

- Solved the **degradation problem**: deeper networks had higher training error
- **Key innovation:** Skip/residual connections: `output = F(x) + x`
  - Layers learn **residual functions** (corrections) rather than full transformations
  - Enables training of networks 100+ layers deep
- Won ILSVRC 2015 (3.57% top-5 error on ImageNet)
- **In CLIP:** Used as one of two image encoder families
  - Modified with ResNet-D improvements, attention pooling, blur pooling
  - Scaled via EfficientNet-style compound scaling (RN50 → RN50x4 → RN50x16 → RN50x64)

### Vision Transformer / ViT (Dosovitskiy et al., 2020) — The Transformer Backbone
> *Reference: `ref/ViT - An Image is Worth 16x16 Words (Dosovitskiy 2020).pdf`*

- Applied the **standard NLP Transformer** directly to images
- **How it works:**
  1. Split image into fixed-size patches (e.g., 16×16 pixels)
  2. Linearly embed each patch → sequence of patch tokens
  3. Add positional embeddings
  4. Process with standard Transformer encoder
  5. Use [CLS] token output for classification
- **Key finding:** ViT beats CNNs when pretrained on **large-scale data** (JFT-300M)
- **In CLIP:** ViT models (ViT-B/32, ViT-B/16, ViT-L/14) achieve the best results
  - ViT-L/14@336px is the highest-performing CLIP model
  - ViTs scale more compute-efficiently than ResNets for contrastive image-text learning

---

## Slide 5: CLIP Method — Overview

### Three-Stage Approach
```
┌─────────────────────────────────────────────────────────┐
│  (1) Contrastive Pre-training                           │
│                                                         │
│   Image Encoder ──→ Image Embedding ──┐                 │
│                                       ├─→ Cosine Sim    │
│   Text Encoder  ──→ Text Embedding  ──┘    Matrix       │
│                                            (N × N)      │
│   Loss: maximize diagonal, minimize off-diagonal        │
├─────────────────────────────────────────────────────────┤
│  (2) Create Zero-Shot Classifier                        │
│                                                         │
│   "A photo of a {dog}"   ──→ Text Embedding ──┐         │
│   "A photo of a {cat}"   ──→ Text Embedding ──┤ Class   │
│   "A photo of a {bird}"  ──→ Text Embedding ──┘ Weights │
├─────────────────────────────────────────────────────────┤
│  (3) Zero-Shot Prediction                               │
│                                                         │
│   Input Image ──→ Image Embedding ──→ argmax(cosine     │
│                                        similarity with  │
│                                        class weights)   │
└─────────────────────────────────────────────────────────┘
```

### Why Contrastive, Not Predictive?
| Approach | Description | Efficiency |
|----------|-------------|------------|
| Image → predict exact caption (Transformer LM) | Generate word-by-word | **1x** (baseline) |
| Image → predict bag-of-words | Predict which words appear | **3x** faster |
| Image ↔ Text contrastive | Match pairs in a batch | **12x** faster |

The contrastive objective is **4x more efficient** than bag-of-words and **12x more efficient** than generative captioning because it only needs to determine *which* text matches *which* image, not generate text from scratch.

---

## Slide 6: CLIP Method — Training Details

### Dataset: WebImageText (WIT)
- **400 million image-text pairs** from the internet
- Constructed by querying with 500,000 text terms:
  - Wikipedia words (frequency ≥ 100)
  - High mutual-information bigrams
  - Wikipedia article titles
  - WordNet synsets
- Up to 20,000 image-text pairs per query
- Text volume comparable to GPT-2's WebText dataset
- **Not publicly released** (proprietary to OpenAI)

### Training Algorithm (Pseudocode)
```python
# Given a batch of N image-text pairs:
I_f = image_encoder(images)       # [N, d_i]
T_f = text_encoder(texts)         # [N, d_t]

# Project to shared embedding space
I_e = L2_normalize(I_f @ W_i)    # [N, d_e]
T_e = L2_normalize(T_f @ W_t)    # [N, d_e]

# Compute N×N cosine similarity matrix
logits = (I_e @ T_e.T) * exp(t)  # t = learned temperature

# Symmetric cross-entropy loss
labels = arange(N)                # diagonal = correct pairs
loss_i = cross_entropy(logits, labels, axis=0)  # image→text
loss_t = cross_entropy(logits, labels, axis=1)  # text→image
loss   = (loss_i + loss_t) / 2
```

### Key Design Choices
- **Learned temperature parameter** τ ≈ 0.07 (scales the logits)
- **Linear projection** to shared space (not nonlinear — simpler than SimCLR)
- **Minimal augmentation**: only random resized crop (unlike SimCLR's heavy augmentation)
- **From scratch**: no pretrained weights for either encoder
- **Mixed precision (FP16)** + gradient checkpointing for efficiency

### Compute Scale
| Model | Training Time | Hardware |
|-------|--------------|----------|
| ViT-L/14 | 12 days | 256 V100 GPUs |
| RN50x64 | 18 days | 592 V100 GPUs |
| All models | 32 epochs on WIT | — |

---

## Slide 7: CLIP Method — Architecture Details

### Text Encoder
- **GPT-2 style** Transformer (decoder-only, causal masking)
- 12 layers, 512 hidden dim, 8 attention heads
- 63M parameters
- BPE tokenization (49,152 vocab), max 76 tokens
- Output: [EOS] token activation → LayerNorm → linear projection

### Image Encoders (8 variants released)

| Model | Type | Input Size | Parameters |
|-------|------|-----------|------------|
| RN50 | ResNet | 224×224 | ~102M |
| RN101 | ResNet | 224×224 | ~120M |
| RN50x4 | ResNet (scaled) | 288×288 | ~178M |
| RN50x16 | ResNet (scaled) | 384×384 | ~291M |
| RN50x64 | ResNet (scaled) | 448×448 | ~420M |
| ViT-B/32 | Transformer | 224×224 | ~151M |
| ViT-B/16 | Transformer | 224×224 | ~150M |
| ViT-L/14 | Transformer | 224×224 | ~428M |

### ResNet Modifications for CLIP
1. **ResNet-D stem**: 3 stacked 3×3 convs replace single 7×7 conv
2. **Blur pooling**: antialiased avg pooling with stride 2
3. **Attention pooling**: multi-head QKV attention replaces global avg pool

### ViT Modifications for CLIP
1. Additional **LayerNorm** after patch + position embeddings
2. **ViT-L/14@336px**: fine-tuned at higher resolution for 1 extra epoch (FixRes technique)

---

## Slide 8: Prompt Engineering & Ensembling

### The Problem with Bare Class Names
- "boxer" → dog breed? athlete? type of shorts?
- "crane" → bird? construction equipment?
- Class names alone are **polysemous and ambiguous**

### Solution: Prompt Templates
```
"A photo of a {class name}."                    → +1.3% on ImageNet
"A photo of a {class name}, a type of pet."     → for Oxford Pets
"A satellite photo of {class name}."            → for satellite imagery
"A photo of a big {class name}."                → for coarse-grained
"A photo of a small {class name}."              → for fine-grained
```

### Prompt Ensembling
- Use **~80 different prompt templates** per dataset
- Compute text embedding for each prompt
- **Average** embeddings across all prompts → single class embedding
- Improvement: **~5 percentage points** on average across 36 datasets
- This is equivalent to **4x more compute** — but at zero extra inference cost!

---

## Slide 9: Results — Zero-Shot Transfer

### ImageNet Zero-Shot
| Model | Top-1 Accuracy | Notes |
|-------|---------------|-------|
| Visual N-Grams (2017) | ~11.5% | First zero-shot attempt |
| CLIP (ViT-L/14@336px) | **76.2%** | Matches supervised ResNet-50! |
| Supervised ResNet-50 | 76.1% | Trained on 1.28M labeled images |

### Zero-Shot CLIP vs. Supervised ResNet-50 (Linear Probe) across 27 datasets
- CLIP **wins on 16 out of 27 datasets** in zero-shot mode
- Strong on: STL-10, CIFAR-10/100, Food101, StanfordCars, Country211
- Weak on: MNIST (~88%), EuroSAT, KITTI, fine-grained species/model recognition

### Datasets Where CLIP Excels (Zero-Shot)
- **General object recognition** (ImageNet, CIFAR)
- **OCR and scene text** (SST, SVHN)
- **Action recognition** (Kinetics-700, UCF101)
- **Geo-localization** (Country211)

### Datasets Where CLIP Struggles
- **MNIST** (~88% — trivially solved by supervised models)
- **Fine-grained classification** (car models, aircraft variants, flower species)
- **Abstract/systematic tasks** (counting, spatial reasoning)
- **Specialized domains** (satellite imagery, medical imaging)

---

## Slide 10: Results — Linear Probe & Few-Shot

### Linear Probe (best representation quality test)
- CLIP ViT-L/14@336px is **best on 21 out of 27 datasets**
- Outperforms Noisy Student EfficientNet-L2 (previous SOTA) on 21/27
- Outperforms SimCLRv2, BiT (Big Transfer), and other transfer methods

### Zero-Shot vs. Few-Shot
```
                     Zero-shot CLIP
                          ↕
                ≈ 4-shot linear probe (average across 20 datasets)

    Dataset-specific variation:
    ├── FER2013, CIFAR10: need 80–180 labeled examples/class to match zero-shot
    ├── Most datasets: ~4–16 labeled examples/class
    └── Flowers102: < 1 labeled example/class needed to beat zero-shot
```

### The Few-Shot Paradox
- On some datasets, CLIP performance **initially drops** when transitioning from zero-shot to 1-shot or 2-shot learning
- This suggests zero-shot representations are structured differently than few-shot adapted ones

---

## Slide 11: Results — Robustness to Distribution Shift

### The Robustness Gap
- Standard ImageNet models degrade significantly on distribution-shifted variants
- They learn **ImageNet-specific** patterns, not truly robust representations

### CLIP Closes This Gap
| Dataset | ResNet-50 (supervised) | CLIP (zero-shot) | Improvement |
|---------|----------------------|-------------------|-------------|
| ImageNet-V2 | ~63% | ~70% | Significant |
| ImageNet-R | Low | +51.2% over RN101 | Dramatic |
| ImageNet-A | Very low | +74.4% over RN101 | Dramatic |
| ImageNet-Sketch | Low | Much higher | Significant |
| ObjectNet | Low | Higher | Significant |

- CLIP **narrows the robustness gap by up to 75%**
- Because CLIP never trained on ImageNet directly, it doesn't overfit to ImageNet's distribution
- The natural language supervision provides **more generalizable representations**

---

## Slide 12: Results — Scaling Behavior

### Compute-Performance Relationship
- Zero-shot error follows a **log-log linear trend** across 44x compute range
- Tested across 5 model sizes (RN50 → ViT-L/14)
- Consistent, predictable improvement with more compute

### Efficiency Comparison
```
Contrastive (CLIP)      ████████████ 12x
Bag-of-Words            ███          3x
Transformer LM (GPT)   █            1x (baseline)
```

### Model Scaling: ResNet vs. ViT
- ViT models achieve **better performance per FLOP** than ResNets
- ViT-L/14 (12 days, 256 GPUs) outperforms RN50x64 (18 days, 592 GPUs)
- Conclusion: **Transformers scale more efficiently** for image-text contrastive learning

---

## Slide 13: Concurrent Work — ALIGN (Jia et al., 2021)

> *Reference: `ref/ALIGN - Scaling Up Visual and Vision-Language Representation Learning (Jia 2021).pdf`*

### ALIGN: A Parallel Validation
- Published nearly simultaneously with CLIP (Feb 2021)
- Same core idea: contrastive learning on web-scraped image-text pairs

### Key Differences from CLIP
| Aspect | CLIP | ALIGN |
|--------|------|-------|
| **Dataset size** | 400M pairs (curated) | 1.8B pairs (noisy, unfiltered) |
| **Image encoder** | ResNet / ViT | EfficientNet |
| **Text encoder** | GPT-2 style | BERT |
| **Data philosophy** | Curated via queries | Scale compensates for noise |

### Why This Matters
- Two independent teams arriving at the same approach validates the paradigm
- ALIGN shows that **even noisy data works** at sufficient scale
- Together, CLIP + ALIGN establish contrastive image-text pretraining as a robust, general approach

---

## Slide 14: Limitations

### 1. Fine-Grained Recognition Failure
- Near-random on: car model years, aircraft variants, flower species
- MNIST: only ~88% (far below SOTA of 99.7%)
- Hypothesis: WIT lacks fine-grained descriptive text

### 2. Abstract & Systematic Tasks
- Struggles with counting objects
- Poor at spatial reasoning ("left of", "behind")
- Difficulty with novel/unseen compositions

### 3. Task Specification Brittleness
- Performance is **highly sensitive** to prompt wording
- "A photo of a {label}" vs. "{label}" → big difference
- Requires careful prompt engineering per dataset

### 4. Not Truly Zero-Shot
- Authors acknowledge CLIP is better described as **"open-vocabulary"** classification
- Evaluation datasets were known at design time
- The class names must still be specified at inference

### 5. Data & Compute Requirements
- 400M image-text pairs (not publicly available)
- Estimated **1000x more compute** than typical supervised training
- Largest model: 18 days on 592 V100 GPUs

### 6. Generative Limitations
- CLIP is **discriminative/embedding only** — cannot generate images or text
- Only computes similarity scores

---

## Slide 15: Broader Impacts & Bias

### Bias Concerns
- Training data reflects **internet demographics**: skewed toward developed nations, younger users, English speakers
- FairFace evaluation revealed **demographic performance disparities** in race and gender
- Performance and exhibited biases shift depending on **how categories are defined**

### Surveillance Risk
- Zero-shot capability means CLIP can be adapted to **surveillance tasks without task-specific data**
- Unlike traditional models, no need to collect labeled surveillance datasets
- Lowers the barrier for misuse

### Positive Applications
- Enables accessibility tools (image description for visually impaired)
- Reduces need for expensive labeled datasets
- More flexible and adaptable visual systems

---

## Slide 16: Downstream Impact — CLIP's Legacy

### CLIP Became a Foundation for Generative AI
| System | How CLIP is Used |
|--------|-----------------|
| **DALL-E 2** (OpenAI) | CLIP text encoder provides prompt embeddings |
| **Stable Diffusion** | CLIP text encoder for conditioning |
| **Midjourney** | Built on CLIP-like embeddings |
| **Flamingo** (DeepMind) | Frozen CLIP encoders in multimodal LLM |

### Open-Source Ecosystem
- **OpenCLIP**: Community reproduction trained on LAION-400M, LAION-2B, DataComp-1B
- Scaled up to ViT-G/14 and beyond
- CLIP embeddings used for **aesthetic ranking** to filter training data (LAION)

### Research Directions Spawned
- **CLIP-guided generation**: using CLIP gradients to steer image generation
- **Zero-shot segmentation**: extending CLIP to pixel-level tasks
- **Multimodal foundation models**: CLIP as the visual backbone for LLMs

---

## Slide 17: Summary & Key Takeaways

### What CLIP Showed
1. **Natural language is a scalable supervision signal** for visual learning
2. **Contrastive objectives** are far more efficient than predictive ones for image-text learning
3. **Zero-shot transfer** can match fully supervised baselines on many tasks
4. **Robustness** improves dramatically when you don't train on a fixed dataset
5. **Prompt engineering** is crucial — and free at inference time

### The Big Picture
```
Traditional CV:  [Fixed Labels] → [Fixed Model] → [One Task]
CLIP:            [Natural Language] → [Flexible Model] → [Any Task]
```

### Why CLIP Matters
- Shifted the paradigm from **task-specific** to **general-purpose** visual understanding
- Bridged the gap between **vision and language** in a simple, scalable way
- Enabled the generative AI revolution (DALL-E 2, Stable Diffusion)
- Proved that **scale + simplicity** often beats **complexity + supervision**

---

## References

1. **Radford et al. (2021)** — "Learning Transferable Visual Models From Natural Language Supervision" (CLIP). *ICML 2021.* arXiv:2103.00020
2. **Chen et al. (2020)** — "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR). arXiv:2002.05709
3. **Zhang et al. (2020)** — "Contrastive Learning of Medical Visual Representations from Paired Images and Text" (ConVIRT). arXiv:2010.00747
4. **Dosovitskiy et al. (2020)** — "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (ViT). arXiv:2010.11929
5. **He et al. (2015)** — "Deep Residual Learning for Image Recognition" (ResNet). arXiv:1512.03385
6. **Li et al. (2017)** — "Learning Visual N-Grams from Web Data" (Visual N-Grams). arXiv:1612.09161
7. **Jia et al. (2021)** — "Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision" (ALIGN). arXiv:2102.05918
