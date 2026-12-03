# elegans 实验总索引

C. elegans 全脑钙成像数据的动力学建模实验,围绕论文的 **TDE-RICA 14 维 motif/occurrence 空间**
(`coeffEmbed2` motif 矩阵,177 细胞,`timeScaleG=5`,`dimEmbed=60`,14 分量)展开。
"lattice" = 每 5 个原始帧一格;`W_k ∈ R^14` 为第 k 个 lattice 帧的 occurrence 坐标。
实验数据的集中整理(全部关键数字 + 机器可读来源对照)见 [REPORT.md](REPORT.md)。

两条主线、六个实验组,全部只读依赖 Google Drive 上的数据与库(见 §6)。

```mermaid
flowchart LR
  subgraph T1["主线 1(motif_toolbox,2026-09) motif 空间线性度"]
    E0["linearity.py `e0`<br/>E0 线性 vs 核"]
    F1["followups.py `followups`<br/>F1 分段线性 / F2 表征"]
    F3["driftrobust.py `driftrobust`<br/>F3 漂移稳健计分"]
    PS["plateau.py `plateau`<br/>变体贪心搜索到平台"]
  end
  subgraph T2["主线 2(motif_toolbox,2026-09 ~ 11)"]
    B1["bakeoff.py `bakeoff` + Kaggle<br/>2A 生成模型竞赛"]
    B2["rslsd_freerun / compare_tderica<br/>/ evaluate_samples + Octave 批<br/>2B rSLDS vs gKDR-GMM"]
    B3["gkdr.py + lab_a/b/c/det<br/>2C gKDR 估计极限 A/B/C/det"]
  end
  T1 -->|"rSLDS/LDS 在 W 空间的合法性"| B1
  B1 --> B2
  B2 -->|"诊断 gKDR 退化原因"| B3
```

主线 1 的结论(rSLDS 线性转移在 W 空间可行、但 W 空间预测上限低于细胞空间)直接引出主线 2 的
bake-off;2B 中 gKDR-GMM 的自由跑退化引出 2C 的归因研究。

---

## 主线 1:motif 空间线性度(`motif_toolbox`,2026-09-08)

数据:6 只虫(idxAnimal 1,2,4,5,6,7),每只 1141 lattice 帧 × 全记录细胞;z-score 后
60 帧(=300 真实帧)窗口 → 14 维 W;预测下一 lattice 帧。随机 80/20("modeling")与
时间 80/20("predicting")两种切分,repeat-last 基线全程对照。
对应论文路线图 item 0:此前全部非线性证据(论文 Ch.2)都是在细胞空间测的。

| 实验 | 脚本 | 问题 | 输出 |
|---|---|---|---|
| E0 线性度判定 | `motif-toolbox e0`(`linearity.py`) | 细胞空间 / W14 空间 / W 滞后一步,ridge vs RBF | `results/mainline1/linearity_results.json`, `linearity.png` |
| F1–F2 分段与表征 | `motif-toolbox followups`(`followups.py`) | k-means 状态分段 ridge、刺激相位分段、PCA30、MLP 读出 | `results/mainline1/followups_results.json`, `followups.png` |
| F3 漂移稳健计分 | `motif-toolbox driftrobust`(`driftrobust.py`) | 时间切分下按 150/300 帧块去均值再算 R2 | `results/mainline1/timesplit_driftrobust.json` |
| 平台搜索 | `motif-toolbox plateau`(`plateau.py`) | 依次加变体,增益 < 0.003 即停 | `results/mainline1/plateau_results.json`, `plateau_run.log` |

### 关键数字(6 虫聚合)

**E0(随机切分,每格 R2)**

| 空间 | 线性 | RBF | 线性度指数 LI=lin/rbf |
|---|---|---|---|
| 细胞空间(60N 特征) | 0.335 | 0.347 | 0.966 |
| W14(14 维) | 0.241 | 0.296 | 0.815 |
| W_{k+1}\|W_k(滞后 1) | 0.998 | 0.998 | ≈1(诊断用,重叠主导) |

时间切分:全体 ≤ 0(细胞线性 +0.009,W14 线性 −0.259,repeat-last r≈0.32 最好)——
复现了论文 Ch.2 "时间外推无人能预测" 的结果。

**F1/F2(随机切分)**:W14_kmeans6 分段 ridge 0.313(vs 全局线性 0.241,+0.07);
per-phase ridge 0.291;相位 sin/cos 特征 0.248(无效);W14 MLP 0.314;PCA30 线性 0.319。

**F3(时间切分,块去均值 R2)**:repeat-last −0.37 / −0.48 / −0.36;cells-linear
−0.01 / −0.01 / **+0.07**(chunk300);W14-linear −0.31 / −0.21 / −0.10;
W14-kmeans-ridge −2.4(发散)。去漂移只能救细胞空间线性模型。

**平台搜索**:最后有效改进 `cells_kmeans6_state` 0.340(稳定性 0.337±0.003);
全程最高 PC70_linear 0.341;参照 cells_RBF 0.347。此后 6 个候选都在 ±0.005 内或更差 →
**平台 ≈ 0.34**,任何廉价变体都无法把 W 空间预测拉到细胞空间水平。

### 主线 1 结论

1. W_{k+1}=f(W_k) 近乎线性(0.998),rSLDS/LDS 在 occurrence 空间的线性转移有依据;
   但从 60 帧窗口预测下一帧时,W14 空间仍有可观非线性核增益(LI 0.815)。
2. W14 空间的可预测上限(≈0.30)低于细胞空间(≈0.35),分段线性/MLP/PCA 都不能
   缩小差距 → 走生成模型(bake-off)而非更强读出。
3. 时间外推对所有条件都不可预测;慢漂移主导,块去均值只救回细胞线性(≈0.07)。

---

## 主线 2:生成模型与 gKDR 估计(`results/bakeoff/` 下 SUMMARY.md 等四份报告)

### 2A 生成模型竞赛(2026-09-08/09,`motif_toolbox/bakeoff.py` + Colab/Kaggle GPU)

6 只虫的 14 维 W 轨迹,条件于前 30 lattice 帧,各模型生成 4 条 ~1100 帧 rollout,
用分布 + 动力学指标(不做时间对齐)对真实 W 打分。模型:deepar(GRU 自回归)、
diffusion(DDPM 段生成)、diffusion_state(DDPM + rSLDS 状态通道)、magi_lite
(学习速度场 SDE)、rslsd_lite(K=6 切换线性动力学 + 方差校准)。

| 模型 | corr_mse ↓ | std ≈1 | tail ≈1 | W1 ↓ | KL ↓ | 核转移 ↓ | 覆盖 ↑ |
|---|---|---|---|---|---|---|---|
| deepar | 0.222 | 5.44 | 0.63 | 0.442 | 2.05 | 1.792 | 0.155 |
| diffusion | **0.050** | 0.93 | 0.91 | 0.031 | 0.58 | 0.119 | 0.520 |
| diffusion_state | 0.075 | 0.97 | 0.90 | 0.033 | 0.62 | 0.123 | 0.593 |
| magi_lite | 0.151 | 1.66 | 1.05 | 0.074 | 2.11 | 0.231 | 0.599 |
| rslsd_lite | 0.068 | 1.14 | 1.16 | **0.015** | **0.23** | **0.035** | **0.626** |

结论:非递归联合生成修复递归采样的长程退化(DeepAR 爆炸);状态条件 +14% 覆盖;
rslsd_lite 动力学/边缘分布最强;无单一赢家(Pareto:diffusion 结构 / rslsd_lite
动力学 / diffusion_state 覆盖)。与旧细胞级生成器(gKDR-GMM/MLP/TCN/TSMixer)对比:
联合隐空间模型 KL 降 4–25×,rslsd_lite 核转移比 gKDR-GMM 好 ~4×。
详见 `results/bakeoff/SUMMARY.md`(含全部 JSON/日志/复现命令)。

### 2B rSLDS vs gKDR-GMM 自由跑(2026-09-24 ~ 11,24 样本)

同一目标细胞格点(每样本自相关选 50–110 个)上,gKDR-GMM(Octave 原仓,K∈{3,4,5},
`data/gkdr_work/run_all.m` 批跑)与 rSLDS-lite(K∈{4,6},`motif_toolbox/rslsd_freerun.py`)各自由跑
601 lattice 帧,经 TDE-RICA 投影到 14 维分量空间用 `tderica` 指标套件打分
(`compare_tderica.py` / `evaluate_samples.py`),另在原始细胞空间直接诊断
(`plot_freerun_results.py`)。24 样本聚合(`compare_tderica_aggregate.json`):

| 指标 | gKDR K3 / K4 / K5 | rSLDS K4 | rSLDS K6 |
|---|---|---|---|
| Wasserstein ↓ | 0.075 / 0.060 / 0.078 | **0.040** | 0.051 |
| KL ↓ | 8.13 / 7.86 / 8.58 | 3.55 | **2.80** |
| 核转移 ↓ | 0.304 / 0.255 / 0.318 | **0.154** | 0.202 |
| std ≈1 | 0.68 / 0.60 / 0.67 | **0.84** | 1.18 |
| 覆盖 ↑ | 0.45 / 0.48 / 0.45 | **0.62** | 0.60 |
| 局部 Jacobian ↓ | 7.12 / **6.74** / 6.86 | 8.38 | 9.11 |

结论:rSLDS 在边缘/转移/覆盖上全面胜出(gKDR 仅保局部 Jacobian 与 DTW/Frechet);
但原始空间诊断反转一半——rSLDS K6 在 5/24 样本上细胞爆炸、per-cell ACF@5 掉到
0.26(真实 0.55,gKDR 0.48):分量空间指标看不见的噪声驱动问题。
详见 `results/bakeoff/rslsd_vs_gkdr_tderica.md`(全部图、逐样本 JSON、复现)。

### 2C gKDR-GMM 估计极限(2026-11,`motif_toolbox/gkdr.py`+`kdr.py` numpy 复刻)

先用 `motif_toolbox/gkdr.py`/`kdr.py` 逐位复刻 Octave 流水线(`motif-toolbox gkdr-validate`:selicell 50/50
一致、B 子空间 ≤1e-8、GMM 参数 ≤2e-6),再做四组对照:

- **C 条件族**(固定 B、200 行):GMM2/单高斯/kNN10/ridge 一步 R2 全在
  0.390–0.414 → 条件族不是瓶颈,信息在特征侧就已丢失。
- **A 训练行数**(样本 1):200/400/950 行 R2 0.485/0.572/0.383(非单调),
  幅度单调升、短滞自相关单调降 → 静态条件密度 + 3 维投影的结构性限制。
- **B 24 样本**:200→400 行在 54–71% 样本上改善 Fréchet/DTW/W1/核转移,全行 75–79%;
  200 行的样本 17 **确定性**递推第 196 步发散至 2.6×10⁷,400 行稳定。
- **det**:`GMMpredict` 每帧每细胞独立采样 + ±3 截断是可见跳变的结构性原因。

详见 `results/bakeoff/gkdr_estimation_report.md`(完整数据)、
`gkdr_briefing_for_professor.md`(中文)/`_en.md`(英文)对外简报。

---

## 目录与文件清单

```
motif_toolbox/   可安装包:paths/metrics/datasets + cli.py + 各实验模块
  ├─ linearity / followups / driftrobust / plateau   主线 1(命令 e0/followups/driftrobust/plateau)
  ├─ export_bundle / bakeoff / rslsd_freerun          2A(bakeoff)
  ├─ compare_tderica / evaluate_samples               2B(compare/evaluate)
  ├─ plot_freerun_results / plot_compare_tderica      2B 图(plot-freerun/plot-compare)
  └─ gkdr / kdr / lab_a|b|c|det / validate_port       2C(gkdr-*)
data/             与代码解耦的输入:bakeoff_data.npz(7.1 MB)、gkdr_work/(251 MB,Octave 批产物)
results/
  ├─ mainline1/     主线 1 输出(4 JSON + 2 PNG + log,172 KB)
  └─ bakeoff/       2A/2B/2C 全部结果:4 份 md 报告、SUMMARY、24 样本 JSON/npz、
                    48 张图、gkdr_lab_arms/{200,400,all}、Kaggle 日志(54 MB)
experiments/      四组实验一键运行脚本 + bakeoff_colab.ipynb(Kaggle/Colab GPU 入口)
```

## 外部依赖(全部在 Google Drive / 远端,本仓不可自含复现)

| 依赖 | 用途 | 引用位置 |
|---|---|---|
| `…マイドライブ/test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat` | motif 矩阵 + 6 虫数据 | `linearity.py` 等主线 1 模块、`export_bundle.py`、`compare_tderica.py` |
| `…マイドライブ/cleandata_smoothened2/<id>_ratio.csv` | 24 样本清洗数据 | `evaluate_samples.py`、2B |
| `<Drive>/TDE-RICA`(tderica Python 库) | 指标套件 | `ELEGANS_TDERICA`,`compare_tderica.py` 导入时注入 sys.path |
| `<Drive>/gKDR-GMM`(Octave 仓) | gKDR 基线原实现 | `data/gkdr_work/run_all.m`(addpath) |
| Kaggle `robinlu2001/tderica-bakeoff`(+ kernel `…-full-run`) | 2A GPU 全量跑 | `kaggle_run*.log` |

## 空占位、孤立项与清理状态

- 2026-12-03 重构为 toolbox:代码并入 `motif_toolbox` 包(可 `pip install -e .`),
  数据/结果与代码解耦(`data/`、`results/`),入口统一为 `motif-toolbox` CLI;
  外部 Drive 路径全部经 `motif_toolbox/paths.py` 的 `ELEGANS_*` 环境变量解析。
- 2026-12-03 已清理(经批准):`__pycache__/` ×3(根、bakeoff、gkdr_lab)、
  `.DS_Store` ×2、`bakeoff/results/bakeoff_results_v4.json`(与 canonical
  `bakeoff_results.json` 逐字节相同,cmp 验证后去重)、`h3_tensors/`(115 MB,
  零引用、来源不明,用户确认删除)、`tools/` 与 `results/closure/`(含 `n2/`,
  空占位,用户确认删除)。
- `results/bakeoff/figs/` 有 fig1/fig2/fig4,无 fig3(编号缺号,非缺文件)。
- `rslsd_vs_gkdr_tderica.md` 等历史报告中的复现命令为重构前路径;现统一走
  `experiments/` 脚本或 `motif-toolbox` 子命令。

## 复现速查

```bash
# 0) 一次性安装(仓库根目录)
python3 -m venv .venv
.venv/bin/pip install -e ".[torch]"        # 不跑 torch 模型可省略 [torch]

# 主线 1(需 Drive .mat,可用 ELEGANS_MAT 覆盖)
sh experiments/run_mainline1.sh            # = e0 && followups && driftrobust && plateau

# 2A(数据包自含;先 export-bundle 重建 data/bakeoff_data.npz)
motif-toolbox export-bundle
motif-toolbox bakeoff --mode full --skip-torch    # numpy 模型本地
# torch 模型:experiments/bakeoff_colab.ipynb 或 Kaggle kernel(见 SUMMARY.md)

# 2B(gKDR 需 Octave + Drive 仓;rSLDS/评估需 tderica 库)
octave --quiet --eval "addpath('<gKDR-GMM>/codes','<gKDR-GMM>/utilities'); run_all(1:24, pwd)"
motif-toolbox evaluate --samples 1-24      # freerun + compare + 聚合 → results/bakeoff/
motif-toolbox plot-freerun --samples 1-24 --detail 1

# 2C(需 data/gkdr_work/;lab 输出为 /tmp scratch)
motif-toolbox gkdr-validate && motif-toolbox gkdr-lab-c \
  && motif-toolbox gkdr-lab-a --rows 200,400,950 \
  && motif-toolbox gkdr-lab-b --samples 1:24 --rows 400 --out /tmp/lab_b_400 \
  && motif-toolbox gkdr-lab-det && motif-toolbox gkdr-report

# 一键分脚本:experiments/run_{mainline1,2a_bakeoff,2b_freerun_compare,2c_gkdr_lab}.sh
```
