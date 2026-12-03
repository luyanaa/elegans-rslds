# C. elegans motif 空间动力学建模:实验数据报告

生成日期 2026-12-03;数据窗口 2026-09-08 ~ 2026-11-12;范围 `/Users/yanlu/Documents/elegans`。
所有数字直接取自仓内机器可读结果(JSON/NPZ/log),逐项与四份既有报告
(`results/bakeoff/{SUMMARY,rslsd_vs_gkdr_tderica,gkdr_estimation_report}.md`)核对一致。
实验结构总览见 `README.md`;本报告是数据的集中整理,不重复各报告的叙述。

## 0. 摘要

围绕论文 TDE-RICA 14 维 motif/occurrence 空间(`coeffEmbed2`,177 细胞,`timeScaleG=5`,
`dimEmbed=60`)的两条主线、六个实验组:

1. **W 空间动力学近乎线性**($W_{k+1}|W_k$ 线性 R²=0.998),rSLDS/LDS 线性转移在 occurrence
   空间有依据;但从 60 帧窗口的下一步预测,W14 空间上限(≈0.30)低于细胞空间(≈0.35),
   13 个变体贪心搜索停在 0.34 平台。
2. **时间外推对所有模型不可预测**(R²≤0),慢漂移主导;块去均值只救回细胞线性模型(≈+0.07)。
3. **生成模型 bake-off(6 虫)**:rslsd_lite(校准切换线性)动力学/边缘最强
   (W1 0.015,KL 0.23,核转移 0.035,覆盖 0.63);diffusion 相关结构最好(0.050);
   状态条件 +14% 覆盖;DeepAR 递归爆炸(std 5.4)。无单一赢家。
4. **24 样本自由跑:rSLDS 分量空间全面胜 gKDR-GMM**(KL 2.8–3.6 vs 7.9–8.6;核转移
   0.15–0.20 vs 0.25–0.32),gKDR 仅保局部 Jacobian;但原始细胞空间反转一半——
   rSLDS per-cell ACF@5 掉到 0.26(真实 0.55),K6 在 5/24 样本爆炸。
5. **gKDR 的瓶颈是训练行数而非条件族**:200 行(交付配置)在样本 17 上确定性发散
   (第 196 步逃出 ±3 带,达 2.6×10⁷);400 行消除爆炸并在 54–71% 样本改善轨迹指标。
   剩余问题是节奏(tempo):所有行数下 lag-1 都太快(0.28–0.50 vs 真实 0.62),
   加行数不可修复。

```mermaid
flowchart LR
  accTitle: Conclusion Chain Across Experiment Groups
  accDescr: Evidence from the linearity study led to the generative bake-off, whose gKDR baseline failure motivated the estimation-limit study; the open tempo problem and next steps follow.

  e0["主线1 E0<br/>W 空间近线性 LI 0.82<br/>预测上限低于细胞空间"] --> ba["2A bake-off<br/>rslsd_lite + diffusion 双主力<br/>DeepAR 递归爆炸"]
  ba --> bb["2B 24 样本<br/>rSLDS 分量空间全胜 gKDR<br/>原始空间 ACF@5 0.26 vs 0.55"]
  bb --> bc["2C 估计极限<br/>瓶颈 = 行数 200 → 400<br/>剩余 = tempo 问题"]
  bc --> nx["下一步<br/>≥400 行基线 + 时间结构/惯性<br/>per-cell ACF 入常规诊断"]
```

## 1. 数据与协议

| 项 | 值 | 出处 |
|---|---|---|
| motif 矩阵 | `coeffEmbed2` (14, 60, 177),`timeScaleG=5` | Drive `test20220308_…captured_comp_and_coeff.mat` |
| 主线 1 数据 | 6 虫 idxAnimal 1,2,4,5,6,7;每虫 1141 lattice 帧 | 同上 `tcrsN3` |
| 主线 2 数据 | 24 样本 `cleandata_smoothened2/<id>_ratio.csv`,145–226 细胞 | Drive |
| lattice | 5 原始帧/步;窗口 60 lattice 帧 = 300 真实帧 | 各脚本 `STEP=5, L=60` |
| 切分 | 随机 80/20("modeling")与时间 80/20("predicting");repeat-last 基线 | `motif_toolbox/linearity.py` |

指标(↓ 越小越好,除标注):corr_mse(相关矩阵 MSE)、std_ratio(≈1)、
tail_decay(std 末 200/首 200,≈1)、W1(sliced Wasserstein)、KL(逐分量均值)、
kernel_transition(转移算子距离)、range_overlap(↑)、DTW、Fréchet、
local Jacobian、lag-1(相邻格相关,真实 ≈0.62)、jump ratio(最大/中位单步变化,真实 ≈16)。

## 2. 主线 1:motif 空间线性度(2026-09-08)

### 2.1 E0:线性 vs 核(`motif_toolbox/linearity.py`,`motif-toolbox e0` → `results/mainline1/linearity_results.json`)

6 虫聚合,每格 R2(vs 测试均值),括号为 Pearson r:

| 条件(随机切分) | 细胞空间 | W14 空间 |
|---|---|---|
| repeat-last | −0.156 (0.43) | — |
| 线性 ridge | 0.335 (0.53) | 0.241 (0.45) |
| RBF 核 | 0.347 (0.54) | 0.296 (0.50) |
| 线性度指数 LI=lin/rbf | **0.966** | **0.815** |
| $W_{k+1}\|W_k$(滞后 1,诊断) | — | 0.998(线性)/ 0.998(核) |

时间切分:全体 ≤0——repeat-last −0.373 (r 0.31)、细胞线性 +0.009 (r 0.28)、
细胞核 −0.027、W14 线性 −0.259 (r 0.18)、W14 核 −0.380;$W_{k+1}$ 仍 0.995/0.986。

逐虫(随机切分,cells/W14 各为 线性/核):

| 虫 | N 细胞 | cells lin / rbf | comps lin / rbf | LI_cells | LI_comps |
|---|---|---|---|---|---|
| animal1 | 83 | 0.374 / 0.396 | 0.228 / 0.310 | 0.945 | 0.736 |
| animal2 | 124 | 0.293 / 0.303 | 0.220 / 0.260 | 0.969 | 0.847 |
| animal4 | 124 | 0.276 / 0.283 | 0.211 / 0.239 | 0.975 | 0.886 |
| animal5 | 141 | 0.301 / 0.306 | 0.233 / 0.273 | 0.984 | 0.854 |
| animal6 | 122 | 0.460 / 0.474 | 0.351 / 0.428 | 0.971 | 0.820 |
| animal7 | 130 | 0.309 / 0.322 | 0.202 / 0.264 | 0.959 | 0.764 |

读法:每虫 LI_cells > LI_comps——细胞空间里核几乎不占便宜,W14 空间核增益更大
(≈+0.05);但两空间的绝对可预测性都是细胞 > W14。$W$ 滞后一步对所有虫近乎线性。

### 2.2 F1/F2:分段线性与表征(`motif_toolbox/followups.py` → `results/mainline1/followups_results.json`)

随机切分聚合 R2:

| 条件 | R2 | 相对 W14 线性 |
|---|---|---|
| W14_linear(参照) | 0.241 | — |
| W14_kmeans6_state(分段 ridge) | 0.313 | +0.072 |
| W14_perphase_ridge(相位分段) | 0.291 | +0.050 |
| W14_linear + sin/cos 相位特征 | 0.248 | +0.007 |
| W14_rbf | 0.296 | +0.055 |
| W14_mlp | 0.314 | +0.073 |
| PC30_linear(PCA-30) | 0.319 | +0.078 |
| PC30_rbf | 0.273 | +0.032 |
| cells_linear(参照) | 0.335 | — |

k-means 状态与刺激相位(周期 P 由总体均值自相关估计):

| 虫 | P(lattice 帧) | 平均驻留(帧) | 切换率 |
|---|---|---|---|
| animal1 | 51 | 55.1 | 0.017 |
| animal2 | 417 | 55.8 | 0.018 |
| animal4 | 40 | 46.8 | 0.020 |
| animal5 | 452 | 56.3 | 0.016 |
| animal6 | 71 | 44.7 | 0.020 |
| animal7 | 341 | 33.2 | 0.027 |

### 2.3 F3:时间切分漂移稳健计分(`motif_toolbox/driftrobust.py` → `results/mainline1/timesplit_driftrobust.json`)

按 P 长度块去均值后的 R2(块 150 / 块 300 lattice 帧),6 虫聚合:

| 条件 | R2 全局 | 块 150 | 块 300 | r |
|---|---|---|---|---|
| repeat-last | −0.368 | −0.481 | −0.361 | 0.316 |
| cells_linear | −0.012 | −0.013 | **+0.072** | 0.276 |
| W14_linear | −0.309 | −0.207 | −0.105 | 0.178 |
| W14_kmeans_ridge | −2.437 | −1.967 | −1.701 | 0.112 |

### 2.4 平台搜索(`motif_toolbox/plateau.py` → `results/mainline1/plateau_results.json`, `plateau_run.log`)

参照(前次运行,同协议):W14 线性 0.241 | W14 RBF 0.296 | W14 MLP 0.314 |
W14 kmeans6 0.313 | PC30 线性 0.319 | cells 线性 0.335 | cells RBF 0.347。

| 变体 | R2 | Δ | 判定 |
|---|---|---|---|
| PC30_kmeans6_state | 0.3344 | +0.0156 | 改进 |
| PC60_kmeans6_state | 0.3195 | −0.0149 | 变差 |
| PC60_MLP | 0.3355 | +0.0011 | 持平 |
| PC30_MLP | 0.3362 | +0.0018 | 持平 |
| PC60_RBF | 0.2657 | −0.0687 | 变差 |
| cells_kmeans6_state | 0.3404 | +0.0060 | 改进(最后一次) |
| PC100_linear | 0.3294 | −0.0109 | 变差 |
| PC80_linear | 0.3389 | −0.0015 | 持平 |
| PC70_linear | 0.3409 | +0.0006 | 持平(全程最高) |
| PC50_linear | 0.3370 | −0.0034 | 变差 |
| PC40_linear | 0.3305 | −0.0099 | 变差 |
| W14_lag3_linear | 0.2699 | −0.0705 | 变差 |

终止:最后一次有效改进 `cells_kmeans6_state` 后,6 个候选均在 ±0.005 内或更差。
稳定性(cells_kmeans6 0.3372±0.0029;PC70 0.3361±0.0047)→ **平台 ≈ 0.34**。

### 2.5 主线 1 小结

1. $W_{k+1}=f(W_k)$ 近乎线性(0.998)→ 线性转移(LDS/rSLDS)在 W 空间合法;
   窗口→下一帧任务中 W14 仍有核可利用的非线性(LI 0.815)。
2. W14 表征预测上限低于细胞空间,分段/MLP/PCA 皆不能弥补 → 转向生成模型。
3. 时间外推无人能预测;漂移吸收后仅细胞线性回到正 R2(0.07)。

## 3. 2A:生成模型 bake-off(`motif_toolbox/bakeoff.py`,Kaggle GPU,epochs 300)

协议:6 虫 14 维 W,条件于前 30 lattice 帧,每模型 4 条 ~1100 帧 rollout,
池化后对真实 W 打分(无时间对齐),对虫取均值。
数值取自 canonical `results/bakeoff/bakeoff_results.json`(mode=full):

| 模型 | corr_mse ↓ | std ≈1 | tail ≈1 | W1 ↓ | KL ↓ | 核转移 ↓ | 覆盖 ↑ |
|---|---|---|---|---|---|---|---|
| deepar(GRU 自回归) | 0.222 | 5.44 | 0.63 | 0.442 | 2.05 | 1.792 | 0.155 |
| diffusion(DDPM 段) | **0.050** | 0.93 | 0.91 | 0.031 | 0.58 | 0.119 | 0.520 |
| diffusion_state(+rSLDS 态) | 0.075 | 0.97 | 0.90 | 0.033 | 0.62 | 0.123 | 0.593 |
| magi_lite(速度场 SDE) | 0.151 | 1.66 | 1.05 | 0.074 | 2.11 | 0.231 | 0.599 |
| rslsd_lite(K=6 切换线性) | 0.068 | 1.14 | 1.16 | **0.015** | **0.229** | **0.035** | **0.626** |

方差校准效应(numpy 模型,校准前 → 后):

| 模型 | std | tail | W1 | KL | 覆盖 |
|---|---|---|---|---|---|
| rslsd_lite | 0.59 → 1.14 | 0.80 → 1.16 | 0.027 → 0.015 | 1.83 → 0.23 | 0.76 → 0.63 |
| magi_lite | 1.79 → 1.66 | 1.34 → 1.05 | 0.080 → 0.074 | 1.90 → 2.11 | 0.56 → 0.60 |

与旧细胞级生成器对比(共享指标;动物 1 / 6 虫均值;方向性对比,非严格 A/B):

| 模型 | W1 | KL | 核转移 |
|---|---|---|---|
| gKDR-GMM(旧) | 0.029 / — | 3.50 / — | 0.090 / — |
| MLP(旧) | 0.033 / — | 1.08 / — | 0.157 / — |
| TCN(旧) | 0.058 / — | 3.99 / — | 0.252 / — |
| TSMixer(旧) | 0.055 / — | 10.02 / — | 0.106 / — |
| deepar | 0.54 / 0.44 | 1.70 / 2.05 | 2.02 / 1.79 |
| diffusion | 0.028 / 0.031 | 0.42 / 0.58 | 0.099 / 0.119 |
| diffusion_state | 0.026 / 0.033 | 0.73 / 0.62 | 0.096 / 0.123 |
| magi_lite | 0.083 / 0.074 | 0.81 / 2.11 | 0.240 / 0.231 |
| rslsd_lite | 0.011 / 0.015 | 0.14 / 0.23 | 0.021 / 0.035 |

结论:非递归联合生成修复递归长程退化;状态条件以小的 corr_mse 代价换 +14% 覆盖;
rslsd_lite 是最强动力学条目;Pareto 前沿 = diffusion(结构)/ rslsd_lite(动力学与边缘)/
diffusion_state(覆盖)。DeepAR 差于所有旧模型。

## 4. 2B:rSLDS vs gKDR-GMM 24 样本自由跑(`motif_toolbox/evaluate_samples.py` 等)

协议:每样本自相关选 50–110 目标细胞(全部按名映入 177 细胞 motif 集,0 缺失);
gKDR-GMM(Octave 原仓,K∈{3,4,5},kGMM=2,200 行)与 rSLDS-lite(K∈{4,6})
各自由跑 601 lattice 帧,投影到 14 分量空间用 tderica 套件打分。
数值取自 `results/bakeoff/compare_tderica_aggregate.json`(n=24):

| 指标 ↓ | gKDR K3 | gKDR K4 | gKDR K5 | rSLDS K4 | rSLDS K6 |
|---|---|---|---|---|---|
| Wasserstein | 0.075 | 0.060 | 0.078 | **0.040** | 0.051 |
| KL(逐分量) | 8.13 | 7.86 | 8.58 | 3.55 | **2.80** |
| 核转移 | 0.304 | 0.255 | 0.318 | **0.154** | 0.202 |
| DTW | 0.283 | 0.261 | 0.292 | **0.244** | 0.285 |
| Fréchet | 0.868 | **0.716** | 0.807 | 0.733 | 0.822 |
| 局部 Jacobian | 7.12 | **6.74** | 6.86 | 8.38 | 9.11 |
| corr-matrix MSE | 0.167 | 0.147 | 0.174 | **0.095** | 0.106 |
| std ratio(≈1) | 0.68 | 0.60 | 0.67 | **0.84** | 1.18 |
| tail decay(≈1) | 1.16 | **1.01** | 0.92 | 1.04 | 1.05 |
| range overlap ↑ | 0.452 | 0.484 | 0.454 | **0.621** | 0.596 |

逐样本胜负(rSLDS 对该样本最优 gKDR,24 胜场):K4 胜 W1 19、KL 19、核转移 21、
corr 15、覆盖 17;K6 胜 KL 22、核转移 18、corr 15、覆盖 18。gKDR 每样本保局部 Jacobian。

同一批自由跑在**原始细胞空间**的直接诊断(不经投影):

| 诊断 | gKDR K3 | K4 | K5 | rSLDS K4 | rSLDS K6 |
|---|---|---|---|---|---|
| per-cell std ratio(中位的中位) | 0.64 | 0.68 | 0.59 | **1.07** | 1.16 |
| >25% 细胞 >3× 真实 std 的样本数 | 0* | 0 | 0 | 1 (#22) | 5 (#3,7,14,22,23) |
| range overlap ↑ | 0.554 | 0.548 | 0.512 | **0.745** | 0.645 |
| corr-matrix MSE ↓ | 0.072 | 0.062 | 0.068 | **0.037** | 0.042 |
| per-cell ACF@1 / @5(真实 0.62/0.55) | 0.49/0.42 | 0.54/0.47 | **0.55/0.48** | 0.46/0.26 | 0.45/0.28 |

\* gKDR K3 在样本 17 部分发散(25% 细胞 >3×,最大 488×);rSLDS K6 的爆炸非孤立
离群(样本 3 上 98% 细胞超 3×,均值 5.9×)。

结论:rSLDS 在分量空间几乎全面胜出,gKDR 保局部 Jacobian 与 DTW/Fréchet(K4);
但原始空间反转——rSLDS 自由跑 per-cell 节奏太噪声驱动(ACF@5 0.26–0.28),
gKDR K5 反而最接近真实持续性。原始 ACF 是单细胞慢动力学的更严诊断。

## 5. 2C:gKDR-GMM 估计极限(`motif_toolbox/gkdr.py`+`kdr.py`,numpy 复刻)

移植验证(`motif-toolbox gkdr-validate`,对照 Octave 工件):selicell 50/50 精确一致;
B 子空间重合 ≤1e-8;GMM 参数差 ≤2e-6;KernelDeriv_chol R 相对差 1.4e-14;
自由跑统计 std 0.649→0.696、lag-1 0.596→0.630(采样差异)。

**C:条件族不是瓶颈**(固定 B、200 行、样本 1、50 目标;一步 R2 / 自由跑诊断):

| 族 | R2 中位 | R2 q10 | std | lag-1 | jump |
|---|---|---|---|---|---|
| GMM2(交付) | 0.390 | −0.036 | 0.683 | 0.608 | 17.0 |
| 单高斯 | 0.412 | 0.003 | 1.251 | 0.842 | 12.4 |
| kNN(10) | 0.409 | 0.021 | 0.674 | 0.684 | 22.3 |
| ridge | 0.414 | 0.009 | 0.858 | 0.701 | 18.3 |
| 真实 | — | — | 1.000 | 0.706 | 23.8 |

四族精度差 0.024 → 信息在特征侧已丢失;连续族(单高斯/ridge)lag-1 升至 0.84/0.70,
证实跳变来自逐帧独立混合模式采样。

**A:行数是杠杆**(样本 1,固定 holdout 191 行):

| 行数 | R2 中位 | q10 | std | lag-1 | jump |
|---|---|---|---|---|---|
| 200 | 0.485 | 0.108 | 0.706 | 0.566 | 15.3 |
| 400 | **0.572** | **0.248** | 0.820 | 0.529 | 10.0 |
| 950(全部) | 0.383 | 0.006 | 0.840 | 0.366 | 9.2 |

R2 非单调:>400 行后新增数据来自局部动力学不同的行为 epoch,单一全局 3 维投影 +
2 分量 GMM 只能折中;幅度单调升、短滞自相关单调降。

**B:24 样本,仅变行数**(同码同种子,配对):

| 指标 | 200 行 | 400 行 | Δ | 400 行更优比例 |
|---|---|---|---|---|
| Fréchet | 0.970 | 0.757 | −0.213 | 71% |
| DTW | 0.283 | 0.265 | −0.019 | 62% |
| Wasserstein | 0.075 | 0.066 | −0.010 | 62% |
| 核转移 | 0.300 | 0.269 | −0.031 | 58% |
| 局部 Jacobian | 6.996 | 7.212 | +0.216 | 4% |
| corr-MSE | 0.171 | 0.144 | −0.027 | 54% |
| 分量 std(≈1) | 0.749 | 0.623 | −0.126 | —(两端皆欠散) |

全行(950)对交付模型:Fréchet 0.713 vs 0.868(75% 样本更优)、DTW 0.245 vs 0.283(79%)、
W1 0.053 vs 0.075(79%)、核转移 0.213 vs 0.304(79%)、corr-MSE 0.110 vs 0.167(75%)、
局部 Jacobian 7.48 vs 7.12(仅 8%)。
per-cell(601 步,无投影):200/400/全行/真实 → std 1.555*/0.783/0.833/1.000,
lag-1 0.500/0.392/0.276/0.620,jump 427*/11.5/8.8/16.2(*被样本 17 主导;剔除后 0.72/0.50/20.0)。

**稳定性:200 行的条件均值映射本身发散**(确定性递推,1200 lattice 步):

| 样本 | 行数 | 确定性递推 | amp@60 | amp@600 |
|---|---|---|---|---|
| 1 | 200 | 稳定,max 1.08 | 0.764 | 0.576(收缩) |
| 1 | 400 / 全 | 稳定 | 0.753 / 0.572 | 0.674 / 0.518 |
| 17 | 200 | **第 196 步发散**,max 2.6×10⁷ | 0.794 | 642 |
| 17 | 400 / 全 | 稳定,max 1.35 / 1.48 | 0.645 / 0.631 | 0.778 / 0.749 |

样本 18 是行数修不好的例外(Fréchet 2.5–3.1,所有行数)——存在与数据量无关的失败模式,
未归因。±3 截断的 100 次重采只约束单帧样本,约束不住递推:失败分支恰把不稳定均值
原样回传。

结论:交付配置的 200 行上限(非 GMM 族)是一阶瓶颈;跳变是结构性(逐帧独立模式采样);
加行数后剩余的 tempo 问题(lag-1 过快、局部 Jacobian 偏硬)不可由行数修复。

## 6. 总结论与下一步

1. 建模载体:occurrence 空间的**切换线性动力学(rslsd_lite)+ 方差校准**是当前最强
   生成基线(2A),其相对 gKDR 的优势在 24 样本上成立(2B),但需治 per-cell 节奏。
2. 诊断纪律:分量空间指标(核转移等)看不见原始空间的失败模式;per-cell ACF/jump
   应入常规评估(2B 教训)。
3. gKDR-GMM 若继续使用:基线应 ≥400 行(纯收益除局部 Jacobian);不要在条件族上加投入。
4. 开放问题:tempo/局部刚性(所有 gKDR 行数与 rSLDS 自由跑共有的 lag-1 过快);
   样本 18 的独立失败模式;W14 空间相对细胞空间的预测上限差距。
5. 建议下一步(汇总自各报告):给条件模型加显式时间结构(前一状态条件、速度/惯性项、
   B 的时间正则);rSLDS 加噪声节奏校准;转移熵估计在此维度下饱和(~2 nats),弃用或改
   逐分量一维估计。

## 7. 结论数字 ↔ 机器可读文件

| 章节 | 数字来源 |
|---|---|
| 2.1 E0 | `results/mainline1/linearity_results.json`(aggregate + animals × splits) |
| 2.2 F1/F2 | `results/mainline1/followups_results.json`(aggregate_random + animals) |
| 2.3 F3 | `results/mainline1/timesplit_driftrobust.json`(aggregate + animals) |
| 2.4 平台 | `results/mainline1/plateau_results.json` + `results/mainline1/plateau_run.log` |
| 3 2A | `results/bakeoff/bakeoff_results.json`(canonical,已核);校准/旧模型表出自 `results/bakeoff/SUMMARY.md` |
| 4 2B | `results/bakeoff/compare_tderica_aggregate.json`(已核);原始空间表出自 `rslsd_vs_gkdr_tderica.md`(源自逐样本 JSON + `rslsd_freerun_*.npz`) |
| 5 2C | `results/bakeoff/gkdr_lab_c.json` + `results/bakeoff/gkdr_lab_arms/{200,400,all}/sample*_*.json`;表格出自 `gkdr_estimation_report.md` |

## 附录 A:清理记录(2026-12-03,经批准)

已删除:`__pycache__/` ×3(根、`bakeoff/`、`bakeoff/gkdr_lab/`)、`.DS_Store` ×2、
`bakeoff/results/bakeoff_results_v4.json`(与 `bakeoff_results.json` 逐字节相同,
cmp 验证)、`h3_tensors/h3b_contract_tensors.npz`(115 MB,仓内零引用,用户确认)、
`tools/` 与 `results/closure/`(含 `n2/` 空占位,用户确认)。

删除后根目录仅余:4 个主线 1 脚本、`results/`(7 个结果文件)、`bakeoff/`、
`README.md`、`REPORT.md`。

## 附录 B:toolbox 重构记录(2026-12-03)

本报告正文的全部数字与结论**不变**;重构只移动了代码与产物位置,入口改为可安装包。

- 代码:全部并入 `motif_toolbox/`(21 模块),`pip install -e .` 后经
  `motif-toolbox <子命令>` 调用(18 个子命令,1:1 对应原脚本;`experiments/` 下
  有四组一键脚本)。`results/` 根目录旧 7 文件 → `results/mainline1/`;
  `bakeoff/results/` → `results/bakeoff/`;`bakeoff/bakeoff_data.npz` → `data/`;
  `bakeoff/gkdr_work/` → `data/gkdr_work/`。
- 数值路径解耦:外部 Drive 输入(motif .mat、cleandata_smoothened2、TDE-RICA 库)
  由 `motif_toolbox/paths.py` 统一解析,可用 `ELEGANS_MAT` / `ELEGANS_CLEAN_DIR` /
  `ELEGANS_TDERICA` 等环境变量覆盖,不再有硬编码绝对路径。
- 本报告 §7 的机器可读来源均指新位置;历史报告
  (`results/bakeoff/*.md`)顶部已加迁移注记,其正文路径为重构前旧路径。
