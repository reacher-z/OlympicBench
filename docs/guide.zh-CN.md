# OlympicBench 中文指南

OlympicBench（`v1.3.0`）是一个面向**编程智能体**的高保真 **3D 全身人形机器人物理奥运基准**。智能体编写 Python 控制器，让 Unitree G1 人形机器人参加奥运项目。基准基于 **MuJoCo** 和 Google DeepMind 的 **MuJoCo Menagerie**（`unitree_g1/g1_with_hands.xml`，43 自由度，带 Dex3 灵巧手）构建，每个项目都打包成 **Harbor / Terminal-Bench 4.0（`schema_version = "1.4"`）** 任务，分数以**经过认证的人类奥运纪录和世界纪录**为基准校准。

**19** 个项目（15 夏季 + 4 冬季）· **43** 自由度 Unitree G1 · 每个策略 **5** 个种子 · 每个项目 **3** 个校准基线 · 世界纪录锚点 **1000** 分

<sub>网站：[olympicbench.com](https://olympicbench.com) · Harbor Hub：[`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) · 代码仓库：[github.com/reacher-z/OlympicBench](https://github.com/reacher-z/OlympicBench)</sub>

## 你在找什么？

| 我想… | 从这里开始 |
| --- | --- |
| 通过 Harbor Hub 运行 | [Harbor 任务包](harbor.md) · [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) |
| 在本地运行策略 | [快速开始](#快速开始) · [任务如何运行](#任务如何运行) · [策略交互指南](https://olympicbench.com/policy/) · [编写策略](https://olympicbench.com/docs/writing-a-policy/) |
| 查看分数与 Elo | [排行榜](leaderboard.md) · [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/) · [计分规则](scoring-rules.md) |
| 观看回放（全部 5 个模型） | [回放链接](replays.md) · [转播回放器](https://olympicbench.com/watch/) |
| 浏览全部 19 个项目 | [项目一览](events.md) · [olympicbench.com/events](https://olympicbench.com/events/) |
| 复现分数 | [用 Harbor 验证器评分](harbor.md#grade-a-policy-locally) · [校准表](SCORING.md) |
| 新增项目 | [新增项目](../CONTRIBUTING.md#adding-an-event) · [仓库结构](repository.md) |

## 新闻

- **[2026.12.08]** OlympicBench 以 [Apache License 2.0](../LICENSE) 开源：19 个项目（15 夏季 + 4 冬季）、基线、转播回放器，以及公开发布在 Harbor Hub 的 [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) 任务集（[harbor.md](harbor.md)）。
- **[2026.12.08]** [olympicbench.com](https://olympicbench.com) 上线：[排行榜](https://olympicbench.com/leaderboard/)、[项目页](https://olympicbench.com/events/)、[策略交互指南](https://olympicbench.com/policy/)，以及浏览器转播回放器 [olympicbench.com/watch](https://olympicbench.com/watch/)。
- **[2026.12.08]** 上线 13 个 v1 计分项目的成绩与回放，涵盖全部 5 位参赛者（GPT 6.1 Sol、GPT 6 Astra、Gemini 4 Neon、Gemini 4 Carbon 与 Reference policy）：[排行榜](leaderboard.md) · [观看回放](replays.md)。

## 任务如何运行

1. 智能体拿到项目的题目说明（`instruction.md`，中文版为 `instruction.zh.md`）、一个起步策略，以及针对标称种子的公开评测脚本。
2. 它交付 `/app/policy.py`，其中定义类 `SubmittedPolicy(AthletePolicy)`。每次尝试开始时调用 `reset(meta)`；`act(obs)` 以 50 Hz 控制频率调用（物理仿真为 500 Hz），返回 `meta["action_dim"]` 个位于 `[action_low, action_high]` 内的值：43 个关节位置目标；四个投掷项目、撑竿跳高和冰壶另有一个释放通道（`action[43] > 0.5`），气手枪另有一个扳机通道。
3. 验证器在隔离的子进程中加载策略。策略只能看到 `obs` 字典和 `meta`，看不到 MuJoCo 的 `MjModel` 或 `MjData`。
4. 每个策略在 5 个种子上运行：标称种子 `0` 和四个留出种子（`101, 202, 303, 404`），后者会扰动风、起始姿态、摩擦和水流。

```python
from olympics.sdk import AthletePolicy, G1StandingHelper


class SubmittedPolicy(AthletePolicy):
    def reset(self, meta):
        self.helper = G1StandingHelper(meta)

    def act(self, obs):
        return self.helper.stand_action.copy()  # replace with a controller
```

## 快速开始

**前置条件：** Python 3.11+。可选：[uv](https://docs.astral.sh/uv/) 用于快速管理环境，Docker 用于运行 Harbor 任务包与纯 CPU 镜像，Node.js 用于本地运行回放器。

在无显示器的机器上，请先设置 MuJoCo 渲染后端：`export MUJOCO_GL=egl`（GPU）或 `export MUJOCO_GL=osmesa`（纯 CPU，需要 libOSMesa）。无显示器时测试套件会自动选择 `egl`。

### 通过 Harbor Hub 运行

全部 19 个任务已公开发布在 [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench)：

```bash
uv tool install harbor
harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

### 安装命令行工具

`olympicbench` 安装包内置全部 19 个项目及固定版本的 Unitree G1 MuJoCo Menagerie 资产。[PyPI](https://pypi.org/project/olympicbench/)

```bash
pip install olympicbench

# 列出自动发现的全部 19 个奥运项目
olympics list

# 在全部 5 个种子上验证单个或全部 19 个项目（Null / Naive / Reference）
olympics verify --event long_jump
olympics verify --event all --full

# 评测一个策略文件（隔离子进程，与正式评分一致）
olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated

# 在真实传感器视觉困难模式下评测（头部相机 + 延迟 + IMU 噪声，无世界坐标）
olympics eval --event alpine_skiing --policy path/to/policy.py:SubmittedPolicy --isolated --sensor-mode real_sensor_vision
```

### 从源码安装（开发模式）

```bash
git clone https://github.com/reacher-z/OlympicBench.git
cd OlympicBench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 测试与代码检查
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts

# 重新生成 docs/SCORING.md、基线排行榜和集锦（artifacts/）以及 benchmark_manifest.json
PYTHONPATH=src .venv/bin/python scripts/build_report.py
```

`olympics eval` 以 JSON 输出完整的 `EventResult`：最佳成绩、分数、奖牌、有效尝试、每次尝试的犯规和指标。加上 `--video-dir <dir>` 还会渲染 MP4。

Docker（纯 CPU，OSMesa 无头渲染）：

```bash
docker build -t olympicbench:base .
docker run --rm olympicbench:base olympics verify --event shot_put
```

## 本地运行转播回放器

```bash
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

计分规则见 [scoring-rules.md](scoring-rules.md)，真实传感器困难模式见 [sensor-modes.md](sensor-modes.md)，Harbor 任务包见 [harbor.md](harbor.md)，仓库结构见 [repository.md](repository.md)，引用和许可证见 [README.zh-CN.md](README.zh-CN.md#引用)。全部文档的索引见 [README.md](README.md)。
