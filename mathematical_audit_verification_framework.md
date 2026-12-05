# Mathematical Verification Framework & Empirical Audit Results (`TUN-MED-MAR-UAV-LITTER`)

This document specifies the **7 mathematical algorithms and statistical tests** executed in `audit.py` to verify the P1 constraints of **GREENATHON 1.0 (`Coastal-FoundationSeg`)**:
1. *Statistiques de la base et équilibrage des classes (obligatoire) : répartition avant et après*
2. *Jeu de test composé d'images jamais vues à l'entraînement et à la validation*
3. *Contrôle visuel et géométrique de la qualité des masques*

For each algorithm, we provide the formal mathematical definition, the **ideal theoretical value**, the **healthy target threshold** for multi-class UAV instance segmentation, the **empirical results** measured on the raw Roboflow export (`7,624 train` / `475 valid` / `1,440 test` images; `20,767` polygon annotations), and a **PASS / WARN / FAIL** verdict.

---

## Notation

Let $K = 7$ be the number of active marine litter classes (`Cardboar`, `Fabrics`, `Glass`, `Metal`, `Other`, `Plastic`, `Wood`). For any split:
* $n_c$ is the count of class $c \in \{1, \dots, K\}$ (evaluated at instance, image, or pixel-area granularity).
* $N = \sum_{c=1}^{K} n_c$ is the total count across all active classes.
* $P = (p_1, \dots, p_K)$ is the empirical class probability distribution with $p_c = \frac{n_c}{N}$.
* $U = \left(\frac{1}{K}, \dots, \frac{1}{K}\right)$ is the ideal uniform target distribution (for $K = 7$, $u_c = \frac{1}{7} \approx 14.29\%$).

---

## Test 1 (T1) — Schema Integrity & Polygon Geometry Verification

### Mathematical Algorithms
1. **Shoelace Formula (Exact Polygon Pixel Area):**
   For a closed polygon with $V$ vertices $\{(x_1, y_1), \dots, (x_V, y_V)\}$ (where $(x_{V+1}, y_{V+1}) = (x_1, y_1)$):
   $$A = \frac{1}{2} \left| \sum_{i=1}^{V} (x_i y_{i+1} - x_{i+1} y_i) \right|$$
   Valid masks must satisfy $V \ge 3$ ($\ge 6$ coordinate values) and $A > 0$.
2. **Topological Validity (Simple Polygon Check):**
   Verified via OGC Simple Features (`shapely.geometry.Polygon.is_valid`), ensuring zero self-intersecting edges, zero duplicate consecutive vertices, and properly closed rings.
3. **Coarse Box-Like Polygon Heuristic:**
   Flags annotations with exactly $V = 4$ vertices ($8$ coordinates), which often indicate bounding boxes masquerading as segmentation masks.
4. **Ghost Category Detection:**
   Identifies any declared category $c \in \mathcal{C}_{\text{JSON}}$ with $n_c = 0$ annotations.

### Ideal vs. Empirical Comparison

| Indicator | Ideal Value | Healthy Target | Raw `TRAIN` | Raw `VALID` | Raw `TEST` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ghost / Empty Categories | $0$ | $0$ | $1$ (`0:objects`) | $1$ (`0:objects`) | $1$ (`0:objects`) | **WARN** (must strip) |
| Empty Segmentations | $0$ | $0$ | $0$ | $0$ | $0$ | **PASS** |
| Zero-Area Masks ($A \le 0$) | $0$ | $0$ | $0$ | $0$ | $0$ | **PASS** |
| Self-Intersecting Polygons | $0$ | $0$ | $0$ | $0$ | $0$ | **PASS** |
| Suspicious 4-Point Polygons | $0$ | $< 0.5\%$ | $7$ ($0.04\%$) | $1$ ($0.09\%$) | $3$ ($0.09\%$) | **PASS** |

* **Interpretation:** Polygon geometry is mathematically clean across all $20,767$ annotations, but the Roboflow ghost category `0:objects` and the `Cardboar` label typo must be normalized before training.

---

## Test 2 (T2) — Multi-Granularity Class Distribution Audit

### Mathematical Formulation
In instance segmentation, class balance must be evaluated simultaneously across three granularities:
$$p_c^{\text{img}} = \frac{n_c^{\text{img}}}{\sum_{j=1}^K n_j^{\text{img}}}, \qquad p_c^{\text{inst}} = \frac{n_c^{\text{inst}}}{\sum_{j=1}^K n_j^{\text{inst}}}, \qquad p_c^{\text{pix}} = \frac{\sum_{m \in \mathcal{M}_c} A(m)}{\sum_{j=1}^K \sum_{m \in \mathcal{M}_j} A(m)}$$
where $\mathcal{M}_c$ is the set of all polygon masks belonging to class $c$.

### Ideal vs. Empirical Comparison (Raw `TRAIN`, $N = 16,362$ instances)

| Class | Ideal Share ($U$) | Raw Instances ($n_c^{\text{inst}}$) | Raw Pixel Share ($p_c^{\text{pix}}$) | Deviation vs. Uniform ($14.29\%$) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plastic** | $14.29\%$ | $\approx 8,000$ ($\approx 48.9\%$) | $\approx 48.3\%$ | $+34.0\%$ (Dominant) | **FAIL** |
| **Fabrics** | $14.29\%$ | $\approx 2,010$ ($\approx 12.3\%$) | $\approx 15.5\%$ | $+1.2\%$ px / $-2.0\%$ inst | **WARN** |
| **Other** | $14.29\%$ | $\approx 1,630$ ($\approx 10.0\%$) | $\approx 6.3\%$ | $-8.0\%$ px (Thin/small) | **FAIL** |
| **Glass** | $14.29\%$ | $\approx 1,600$ ($\approx 9.8\%$) | $\approx 10.8\%$ | $-3.5\%$ px | **WARN** |
| **Cardboar** | $14.29\%$ | $\approx 1,130$ ($\approx 6.9\%$) | $\approx 6.7\%$ | $-7.6\%$ px | **FAIL** |
| **Metal** | $14.29\%$ | $\approx 1,070$ ($\approx 6.5\%$) | $\approx 6.9\%$ | $-7.4\%$ px | **FAIL** |
| **Wood** | $14.29\%$ | $\approx 830$ ($\approx 5.1\%$) | $\approx 5.5\%$ | $-8.8\%$ px (Most starved) | **FAIL** |

* **Interpretation:** `Plastic` consumes nearly half of both instances and mask pixels, while `Wood`, `Metal`, `Cardboar`, and `Other` are severely under-represented. Notably, `Fabrics` exceeds the uniform pixel share despite low instance count, proving why pixel-area tracking is mandatory alongside instance counts.

---

## Test 3 (T3) — Multi-Class Imbalance & Diversity Indices

### Mathematical Algorithms
1. **Imbalance Ratio ($IR$):**
   $$IR = \frac{\max_c n_c}{\min_c n_c} \in [1, \infty)$$
2. **Gini Index ($G$):**
   $$G = \frac{\sum_{i=1}^K \sum_{j=1}^K |n_i - n_j|}{2 K \sum_{c=1}^K n_c} \in \left[0, 1 - \frac{1}{K}\right]$$
3. **Pielou's Evenness Index / Normalized Shannon Entropy ($J'$):**
   $$H(P) = -\sum_{c=1}^K p_c \ln(p_c), \qquad J' = \frac{H(P)}{\ln K} \in [0, 1]$$
4. **Multi-Class Imbalance Degree ($ID$) — Ortigosa-Hernández et al. (2017):**
   Let $m = \left|\left\{c : p_c < \frac{1}{K}\right\}\right|$ be the number of minority classes, $d_H(P, U) = \frac{1}{\sqrt{2}}\sqrt{\sum_{c=1}^K (\sqrt{p_c} - \sqrt{1/K})^2}$ be the Hellinger distance, and $I_m$ be the maximally imbalanced distribution with exactly $m$ minority classes:
   $$ID(P) = \frac{d_H(P, U)}{d_H(I_m, U)} + (m - 1)$$
5. **Effective Number of Samples ($E_{n_c}$) & Effective IR — Cui et al. (CVPR 2019):**
   With prototype-overlap hyperparameter $\beta = 0.999$:
   $$E_{n_c} = \frac{1 - \beta^{n_c}}{1 - \beta}, \qquad IR_{\text{eff}} = \frac{\max_c E_{n_c}}{\min_c E_{n_c}}$$
6. **Pre-Augmentation Redundancy Factor:**
   $$\rho_{\text{aug}} = \frac{|\text{Total Images}|}{|\text{Unique Source Stems}|}$$

### Ideal vs. Empirical Comparison

| Metric | Ideal Value | Healthy Target | Raw `TRAIN` | Raw `VALID` | Raw `TEST` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Imbalance Ratio ($IR$) | $1.00$ | $\le 2.50$ | **$9.52$** | $10.77$ | $8.99$ | **FAIL** |
| Gini Index ($G$) | $0.000$ | $\le 0.150$ | **$0.417$** | $0.454$ | $0.419$ | **FAIL** |
| Pielou's Evenness ($J'$) | $1.000$ | $\ge 0.900$ | **$0.815$** | $0.788$ | $0.814$ | **FAIL** |
| Imbalance Degree ($ID$) | $0.000$ | $< 1.500$ | **$5.361$** | $4.430$ | $5.362$ | **FAIL** |
| Effective $IR$ ($IR_{\text{eff}}$) | $1.00$ | $\le 1.50$ | $1.76$ | $8.43$ | $4.87$ | **WARN / FAIL** |
| Augmentation Ratio ($\rho_{\text{aug}}$) | $1.00\times$ (raw) | $1.00\times$ in val/test | $2.20\times$ | **$1.06\times$** | **$1.17\times$** | **FAIL** (val/test augmented) |

* **Interpretation:** $ID = 5.361$ formally proves that $\lfloor 5.361 \rfloor + 1 = 6$ of the $7$ classes are minority classes. Furthermore, $\rho_{\text{aug}} > 1.00\times$ in `valid` and `test` proves that pre-augmented copies contaminated the evaluation splits.

---

## Test 4 (T4) — Formal Uniformity & Information-Theoretic Divergence Tests

### Mathematical Algorithms
1. **Pearson's Chi-Square ($\chi^2$), Log-Likelihood Ratio ($G$-test) & Cohen's $w$ Effect Size:**
   Testing $H_0: P = U$ with expected count $E_c = \frac{N}{K}$:
   $$\chi^2 = \sum_{c=1}^K \frac{(n_c - E_c)^2}{E_c}, \qquad G = 2\sum_{c=1}^K n_c \ln\!\left(\frac{n_c}{E_c}\right), \qquad w = \sqrt{\frac{\chi^2}{N}}$$
   Cohen's standard effect-size thresholds: $w < 0.10$ (negligible), $0.10 \le w < 0.30$ (small/mild), $0.30 \le w < 0.50$ (medium), $w \ge 0.50$ (large/severe).
2. **Jensen-Shannon Divergence ($D_{JS}$, base 2):**
   Symmetric, bounded in $[0, 1]$ bits, with midpoint distribution $M = \frac{1}{2}(P + U)$:
   $$D_{JS}(P \,\|\, U) = \frac{1}{2}\sum_{c=1}^K p_c \log_2\!\left(\frac{p_c}{m_c}\right) + \frac{1}{2}\sum_{c=1}^K u_c \log_2\!\left(\frac{u_c}{m_c}\right)$$
3. **Total Variation Distance ($TVD$):**
   $$TVD(P, U) = \frac{1}{2}\sum_{c=1}^K |p_c - u_c| \in [0, 1]$$
   Represents the exact fraction of total instances that would need to be reallocated to achieve perfect uniformity.

### Ideal vs. Empirical Comparison

| Metric | Ideal Value | Healthy Target | Raw `TRAIN` | Raw `VALID` | Raw `TEST` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cohen's $w$ ($\chi^2$ effect) | $0.000$ | $< 0.150$ | **$1.005$** | $1.076$ | $1.010$ | **FAIL** (Extreme) |
| Jensen-Shannon ($D_{JS}$) | $0.0000$ bits | $< 0.0300$ bits | **$0.1144$ bits** | $0.1320$ bits | $0.1150$ bits | **FAIL** |
| Total Variation ($TVD$) | $0.000$ | $< 0.100$ | **$0.347$** | $0.370$ | $0.349$ | **FAIL** |

* **Interpretation:** Cohen's $w > 1.0$ is more than double Cohen's "severe" threshold ($0.50$), and $TVD = 0.347$ shows that $34.7\%$ of the entire training probability mass is concentrated in excess above the uniform target.

---

## Test 5 (T5) — Multi-Label Co-Occurrence Entanglement (NPMI & Matrix Drift)

### Mathematical Algorithms
1. **Normalized Pointwise Mutual Information ($\text{NPMI}$):**
   For every class pair $(i, j)$ co-occurring in the same drone image:
   $$\text{NPMI}(i, j) = \frac{\ln \frac{P(i, j)}{P(i)P(j)}}{-\ln P(i, j)} \in [-1, +1]$$
   where $+1$ means perfect co-occurrence, $0$ means statistical independence, and $-1$ means mutual exclusion.
2. **Co-Occurrence Matrix Drift ($\delta_{\text{co}}$, Before vs. After Balancing):**
   Let $\tilde{C} = \frac{1}{|\text{Images}|} C$ be the normalized co-occurrence matrix. Matrix drift is measured by the relative Frobenius norm:
   $$\delta_{\text{co}} = \frac{\|\tilde{C}_{\text{bal}} - \tilde{C}_{\text{raw}}\|_F}{\|\tilde{C}_{\text{raw}}\|_F}$$

### Ideal vs. Empirical Status
* **Ideal / Target:** Majority-class (`Plastic`) growth during balancing $< 15\%$ (ideally $0\%$ via instance-level Copy-Paste), with controlled co-occurrence drift $\delta_{\text{co}}$.
* **Raw Baseline Observation:** With an average of $2.15$ annotations per image in raw `train` ($16,362 / 7,624$), minority classes frequently co-occur with `Plastic` in "polytrash" frames. This mathematically rules out naive image-level oversampling and establishes the baseline $\tilde{C}_{\text{raw}}$ for the post-balancing comparison.

---

## Test 6 (T6) — UAV Scale & 2D Spatial Distribution Integrity

### Mathematical Algorithms
1. **2D Spatial Grid Evenness ($J'_{\text{spatial}}$):**
   Mask centroids $(c_x / W, c_y / H) \in [0, 1]^2$ are binned into an $8 \times 8$ grid ($B = 64$ cells) with empirical distribution $q_b$:
   $$J'_{\text{spatial}} = \frac{-\sum_{b=1}^{64} q_b \ln(q_b)}{\ln(64)} \in [0, 1]$$
2. **Scale Preservation Tests (Before vs. After Balancing):**
   For relative mask areas $r = \frac{A}{W \cdot H}$:
   * **Two-Sample Kolmogorov-Smirnov Statistic:** $D_{\text{KS}} = \sup_x |F_{\text{raw}}(x) - F_{\text{bal}}(x)|$
   * **Wasserstein-1 (Earth Mover's) Distance:** $W_1(F_{\text{raw}}, F_{\text{bal}}) = \int_{-\infty}^{\infty} |F_{\text{raw}}(x) - F_{\text{bal}}(x)|\,dx$

### Ideal vs. Empirical Comparison

| Metric | Ideal Value | Healthy Target | Raw `TRAIN` | Raw `VALID` | Raw `TEST` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Spatial Evenness ($J'_{\text{spatial}}$) | $1.000$ | $\ge 0.850$ | **$0.999$** | **$0.993$** | **$0.996$** | **PASS** |
| Scale Shift ($D_{\text{KS}}, W_1$) | $0.000$ | Low $W_1$ (post-bal) | *Baseline recorded* | — | — | **Pending After-Run** |

* **Interpretation:** Spatial coverage across the $8 \times 8$ drone frame grid is nearly uniform ($0.993\text{–}0.999$). Our Copy-Paste balancer must sample inverse-occupancy grid cells so $J'_{\text{spatial}}$ remains $\ge 0.95$ after balancing.

---

## Test 7 (T7) — Unseen Test Integrity & Zero-Leakage Verification

### Mathematical Algorithms
1. **Exact Source-Stem Overlap:**
   Strips Roboflow augmentation suffixes (`.rf.<hash>`) to recover the canonical tile stem $s(f)$ and computes the cross-split intersection:
   $$L_{\text{stem}}(A, B) = |S_A \cap S_B|$$
2. **64-Bit Perceptual Difference Hash (`dHash`) Hamming Distance:**
   Each image is converted to grayscale, resized to $9 \times 8$, and encoded into a 64-bit binary vector $h \in \{0, 1\}^{64}$ where $h_{r,c} = \mathbb{I}[I(r, c+1) > I(r, c)]$. Cross-split distance is the Hamming distance:
   $$d_{\text{Ham}}(h_i, h_j) = \sum_{b=1}^{64} (h_{i,b} \oplus h_{j,b})$$
   Any pair with $d_{\text{Ham}} \le 5$ is flagged as a near-duplicate leak.

### Ideal vs. Empirical Comparison

| Leakage Check | Ideal Value | Healthy Target | Empirical Result (Raw Roboflow) | Leak Rate | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train vs. Test** — Shared Source Stems | $0$ | $0$ | **$1,114$ / $1,233$ test stems** | **$90.3\%$** | **CRITICAL FAIL** |
| **Train vs. Test** — `dHash` $\le 5$ Pairs | $0$ | $0$ | **$788$ near-duplicate pairs** | — | **CRITICAL FAIL** |
| **Train vs. Valid** — Shared Source Stems | $0$ | $0$ | **$399$ / $448$ val stems** | **$89.1\%$** | **CRITICAL FAIL** |
| **Train vs. Valid** — `dHash` $\le 5$ Pairs | $0$ | $0$ | **$267$ near-duplicate pairs** | — | **CRITICAL FAIL** |

* **Interpretation:** The raw Roboflow split suffers catastrophic cross-split contamination caused by pre-split augmentation. Rebuilding the split by grouping on **parent drone frame IDs** (eliminating both `.rf.` siblings and 50%-overlapping UAV tiles) is mandatory before training any P2 baseline.

---

## Scientific References

1. **Umbrella Reference (Object Detection & Segmentation Imbalance):** Oksuz, K., Cam, B. C., Kalkan, S., & Akbas, E. (2021). *Imbalance Problems in Object Detection: A Review.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 43(10), 3388–3415. DOI: `10.1109/TPAMI.2020.2981890`.
2. **Multi-Class Imbalance Degree ($ID$):** Ortigosa-Hernández, J., Inza, I., & Lozano, J. A. (2017). *Measuring the class-imbalance extent of multi-class problems.* Pattern Recognition Letters, 98, 32–38. DOI: `10.1016/j.patrec.2017.08.002`.
3. **Effective Number of Samples ($E_{n_c}$):** Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). *Class-Balanced Loss Based on Effective Number of Samples.* IEEE/CVF CVPR 2019, pp. 9260–9269. DOI: `10.1109/CVPR.2019.00949`.
4. **Long-Tail Instance Segmentation & Scale Analysis:** Gupta, A., Dollár, P., & Girshick, R. (2019). *LVIS: A Dataset for Large Vocabulary Instance Segmentation.* IEEE/CVF CVPR 2019, pp. 5351–5359. DOI: `10.1109/CVPR.2019.00550`.
5. **Jensen-Shannon Divergence ($D_{JS}$):** Lin, J. (1991). *Divergence measures based on the Shannon entropy.* IEEE Transactions on Information Theory, 37(1), 145–151. DOI: `10.1109/18.61115`.
6. **Shannon Entropy & Pielou's Evenness ($J'$):** Shannon, C. E. (1948), *Bell System Technical Journal*, 27(3), 379–423; Pielou, E. C. (1966), *Journal of Theoretical Biology*, 13, 131–144.
7. **Chi-Square & Cohen's $w$:** Pearson, K. (1900), *Philosophical Magazine*, 50(302), 157–175; Cohen, J. (1988), *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.).
8. **Kolmogorov-Smirnov & Wasserstein-1 Distance:** Massey, F. J. (1951), *JASA*, 46(253), 68–78; Villani, C. (2009), *Optimal Transport: Old and New*, Springer.