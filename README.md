<h1 align="center">Weak-to-Strong Generalization via Direct On-Policy Distillation</h1>

<p align="center">
  <b>Transfer RL-discovered policy shifts from weak teachers to stronger students.</b>
</p>

<p align="center">
  Shiyuan Feng<sup>*,1</sup> · Huan-ang Gao<sup>*,2</sup> · Haohan Chi<sup>*,2</sup> · Yong Yan<sup>2</sup> · Hanlin Wu<sup>2</sup> · Zhilong Zhang<sup>2</sup> · Zheng Jiang<sup>2</sup> · Bingxiang He<sup>2</sup> · Hao Zhou<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Peking University &nbsp;·&nbsp; <sup>2</sup>Tsinghua University
</p>

<p align="center">
  * Equal contribution
</p>

<p align="center">
  <a href="https://c7w.github.io/Direct-OPD/">
    <img src="https://img.shields.io/badge/Project-Page-0A8AA0?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2607.05394">
    <img src="https://img.shields.io/badge/arXiv-2607.05394-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  <a href="https://swanlab.cn/@c7w/D-OPD/v0/overview">
    <img src="https://img.shields.io/badge/SwanLab-Experiment%20Logs-4F46E5?style=for-the-badge" alt="SwanLab Logs">
  </a>
</p>

Direct-OPD transfers the policy shift learned by a small RL teacher to a stronger student, instead of asking the student to imitate the teacher's final distribution. Given a pre-RL teacher reference $\pi_{T_{\mathrm{ref}}}$ and a post-RL teacher $\pi_T$, Direct-OPD reads the teacher's RL-induced change as a dense token-level implicit reward:

$$
\Delta_T(y \mid x)=\log \pi_T(y \mid x)-\log \pi_{T_{\mathrm{ref}}}(y \mid x)
$$

The student remains on-policy: rollouts come from the current student, while the teacher/reference log-ratio scores the candidate tokens the student actually considers. This repository contains the training code used for the JustRL-to-Qwen Direct-OPD experiment, built on a patched `verl` codebase.

## Highlights

- Weak RL teachers can improve stronger students by transferring the direction learned during RL.
- Direct-OPD avoids matching the post-RL teacher endpoint, which can import the weak teacher's capacity ceiling.
- Small-model RL followed by Direct-OPD reduces the need to rediscover credit assignment on larger models.
- Policy shifts learned by different RL processes can be applied sequentially to the same student.

## Quick Start

Install dependencies:

```bash
conda create -n direct-opd python=3.12
conda activate direct-opd

cd verl
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install math-verify pyarrow transformers
cd ..
```

Place or symlink model weights and the training parquet under the default paths described in [docs/setup.md](./docs/setup.md), then launch:

```bash
bash scripts/train_justrl_qwen.sh
```

For custom model paths, logging, and launch options, see [docs/setup.md](./docs/setup.md).

## Repository Layout

```text
datasets/eval/        validation parquets used by the training script
scripts/              experiment launch scripts
verl/                 patched verl source tree
docs/setup.md         setup, path, and launch notes
reproduce_figures/    SwanLab raw log exporter, CSVs, and figure plotting scripts
```

## Experiment Logs (SwanLab)

All training trajectories, validation curves, overlap ratios, entropy diagnostics, and dense token rewards reported in the paper are publicly available in the [SwanLab `c7w/D-OPD` project](https://swanlab.cn/@c7w/D-OPD/v0/overview).

### Main Policy-Shift Transfers (Table 1, Figs. 1, 2, 5, 6, 10, 11)

| Setting | Teacher Pair | Student | Config | SwanLab Run |
|---|---|---|---|---|
| JustRL Transfer (Main) | R1-Distill-1.5B → JustRL-1.5B | Qwen3-1.7B | Adaptive KL, 2k | [`20260603_JustRL_Qwen3_1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/xzwu40tcw1by8dpuxpb2o/chart) |
| JustRL Transfer (Main) | R1-Distill-1.5B → JustRL-1.5B | Qwen3-4B | KL = 2, 2k | [`JustRL_4B_KL2_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/yxetzqhwbukbkg249wkl6/chart) |
| JustRL Transfer (Main) | R1-Distill-1.5B → JustRL-1.5B | R1-Distill-7B | Adaptive KL, 2k | [`20260603_JustRL_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/gt2egbaop5s1pan7ifm5c/chart) |
| QuestA Transfer (Main) | Nemotron-1.5B → QuestA-Nemotron-1.5B | Qwen3-1.7B | KL = 0.8, 2k | [`20260605_QuestA_Nemotron_Qwen3_1_7B_KL0.8_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/6fxu51wdm9ha5gci8nzlz/chart) |
| QuestA Transfer (Main) | Nemotron-1.5B → QuestA-Nemotron-1.5B | R1-Distill-7B | KL = 1.5, 2k | [`20260605_QuestA_Nemotron_R1_7B_KL1.5_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/htxcxm38fn9emno1b5o66/chart) |
| Endpoint OPD Baseline | JustRL-1.5B (vanilla OPD) | R1-Distill-7B | 2k | [`20260611_VanillaOPD_JustRL_R1_7B_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/9ia4btlu4sujvmgl8w6b9/chart) |

### Weak-to-Strong RL Checkpoint Transfers & Sequential Composition (Figs. 3, 4)

| Experiment | Description | SwanLab Run |
|---|---|---|
| Small-Teacher Transfer (`T300`) | R1-Distill-1.5B RL step 300 → R1-Distill-7B | [`20260603_StepTeacher300_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/v52bv9gze73fbty1c39xb/chart) |
| Small-Teacher Transfer (`T600`) | R1-Distill-1.5B RL step 600 → R1-Distill-7B | [`20260603_StepTeacher600_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/3p8zxfdpw3vfkpgn5mbhj/chart) |
| Small-Teacher Transfer (`T900`) | R1-Distill-1.5B RL step 900 → R1-Distill-7B | [`20260603_StepTeacher900_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/mv4gnskqwxpkti36qholu/chart) |
| Small-Teacher Transfer (`T1200`) | R1-Distill-1.5B RL step 1200 → R1-Distill-7B | [`20260603_StepTeacher1200_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/4c6q99p9gvu50lohkwksd/chart) |
| Small-Teacher Transfer (`T1500`) | R1-Distill-1.5B RL step 1500 → R1-Distill-7B | [`20260606_ReRun_StepTeacher1500_R1_7B_AdaptiveKL_EPS0p01_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/t6o54n3qicxb3pip26uh1/chart) |
| Qwen3 Nonthinking (`T100`) | Qwen3-1.7B-nonthinking RL step 100 → Qwen3-4B | [`20260614_RLOPD_TeacherCKPT100_Qwen3_4B_Nonthinking_KL1_LEN1k`](https://swanlab.cn/@c7w/D-OPD/runs/6wnjp6oujux1ratz641uz/chart) |
| Sequential Composition (Stage 2) | QuestA-Nemotron continued from JustRL ckpt 300 (Qwen3-1.7B) | [`20260606_ContinueOPD_QuestA_Nemotron_Qwen3_1_7B_CKPT300_KL1_Seed185599225_LEN2k`](https://swanlab.cn/@c7w/D-OPD/runs/nf1q591z20thk08q973g9/chart) |

### Response-Length & KL Sweeps (Figs. 7, 9)

| Sweep | Student | Configs & SwanLab Runs |
|---|---|---|
| Length Sweep (JustRL, KL = 1) | Qwen3-1.7B | [512](https://swanlab.cn/@c7w/D-OPD/runs/in02qlj2v44t6o5r03g24/chart) · [2k](https://swanlab.cn/@c7w/D-OPD/runs/eii3vyog3d1vqy6z4m7zt/chart) · [4k](https://swanlab.cn/@c7w/D-OPD/runs/941xk9h39c5larll1ukaz/chart) |
| Length Sweep (JustRL, KL = 1) | R1-Distill-7B | [512](https://swanlab.cn/@c7w/D-OPD/runs/5nt02qv2qz4vipeg2j05c/chart) · [2k](https://swanlab.cn/@c7w/D-OPD/runs/wfhlwoybvhwoiqazwp0tb/chart) · [4k](https://swanlab.cn/@c7w/D-OPD/runs/asrkgg4oqnep5mvepy7gd/chart) |
| KL Sweep (JustRL, 2k) | R1-Distill-7B | [KL = 1](https://swanlab.cn/@c7w/D-OPD/runs/wfhlwoybvhwoiqazwp0tb/chart) · [KL = 1.5 (steps 1–28)](https://swanlab.cn/@c7w/D-OPD/runs/f6lh8qsm528id17u4kzdn/chart) / [(steps 21–300)](https://swanlab.cn/@c7w/D-OPD/runs/nj4npo54km1f97hi4ww6i/chart) · [KL = 2](https://swanlab.cn/@c7w/D-OPD/runs/nh6htm7njt7qqmu9cnb10/chart) · [Adaptive KL](https://swanlab.cn/@c7w/D-OPD/runs/gt2egbaop5s1pan7ifm5c/chart) |
| KL Sweep (JustRL, 2k) | Qwen3-1.7B | [KL = 1](https://swanlab.cn/@c7w/D-OPD/runs/eii3vyog3d1vqy6z4m7zt/chart) · [KL = 1.5](https://swanlab.cn/@c7w/D-OPD/runs/c9oev1vsznxc3jr9yb4f0/chart) · [KL = 2](https://swanlab.cn/@c7w/D-OPD/runs/wfy9wywn25k41eh0hratd/chart) · [Adaptive KL](https://swanlab.cn/@c7w/D-OPD/runs/xzwu40tcw1by8dpuxpb2o/chart) |
| KL Sweep (QuestA, 2k) | Qwen3-1.7B | [KL = 0.8](https://swanlab.cn/@c7w/D-OPD/runs/6fxu51wdm9ha5gci8nzlz/chart) · [KL = 1](https://swanlab.cn/@c7w/D-OPD/runs/bmny8db3fo24ox6hlr6zp/chart) · [KL = 1.5](https://swanlab.cn/@c7w/D-OPD/runs/qjrtkidf246lndg87d4wh/chart) · [Adaptive KL](https://swanlab.cn/@c7w/D-OPD/runs/fz7jm1kr5nolyznbg1s4k/chart) |

## Reference

```bibtex
@article{feng2026weak,
  title={Weak-to-Strong Generalization via Direct On-Policy Distillation},
  author={Feng, Shiyuan and Gao, Huan-ang and Chi, Haohan and Yan, Yong and Wu, Hanlin and Zhang, Zhilong and Jiang, Zheng and He, Bingxiang and Zhou, Hao},
  journal={arXiv preprint arXiv:2607.05394},
  year={2026}
}
```
