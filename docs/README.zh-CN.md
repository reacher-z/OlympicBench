<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/wordmark-dark.svg">
  <img alt="OlympicBench" src="brand/wordmark-light.svg" width="375">
</picture>

<h3>OlympicBench: Can Agents Win Olympic Events?</h3>

<p>智能体能赢下奥运项目吗？</p>

19 个奥运项目，一台仿真的 Unitree G1 人形机器人。编程智能体编写控制器；<br>每项成绩均以经过认证的人类世界纪录为基准校准。

<p>
<a href="https://olympicbench.com"><img alt="Website: olympicbench.com" src="https://img.shields.io/badge/website-olympicbench.com-005EFF"></a>
<a href="https://olympicbench.com/watch/"><img alt="Watch replays" src="https://img.shields.io/badge/watch-replays-FF0000"></a>
<a href="https://mujoco.org"><img alt="Physics: MuJoCo" src="https://img.shields.io/badge/physics-MuJoCo-000000"></a>
<a href="https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench"><img alt="Harbor Hub: olympicbench/OlympicBench" src="https://img.shields.io/badge/Harbor%20Hub-olympicbench%2FOlympicBench-0FA911"></a>
<a href="harbor.md"><img alt="19 Harbor tasks" src="https://img.shields.io/badge/Harbor-19%20tasks-FFDB00"></a>
</p>

[快速开始](#快速开始) · [排行榜](#排行榜) · [回放](#观看回放) · [项目](events.md) · [策略与评测](https://olympicbench.com/policy/) · [文档](README.md) · [网站](https://olympicbench.com) · [引用](#引用) · [English](../README.md)

</div>

<p align="center">
<a href="https://olympicbench.com/watch/"><img src="replay/gallery/hero_sprint.jpg" alt="转播回放器中的 100 米短跑" width="100%"></a>
<br><sub>转播回放器中的 100 米短跑 · <a href="https://olympicbench.com/watch/">打开回放器</a> · <a href="replays.md">全部 5 个模型回放</a></sub>
</p>

OlympicBench（`v1.3.0`）是一个面向**编程智能体**的 3D 全身人形机器人物理基准，基于 MuJoCo 和 43 自由度的 Unitree G1 构建。智能体为 19 个项目（15 夏季 + 4 冬季）编写 Python 控制器（`SubmittedPolicy`），所有项目均打包为 [Harbor 任务](harbor.md)，在 5 个种子上评分并以人类世界纪录为基准校准（1000 分）。详见[中文指南](guide.zh-CN.md)和[全部 19 个项目](events.md)。

## 排行榜

前沿编程智能体为 13 个 v1 项目各编写了一个控制器，在 5 个种子上评分（通过条件：≥650 分且 ≥3/5 个种子有效）。**Elo (0–100%)** 为 Bradley-Terry 评分对 1500 分场均水平的期望胜率（[公式与分项成绩](leaderboard.md)）。

| 模型 | 通过 | 世界纪录 | 金牌 | 银牌 | 铜牌 | 十项全能 (10) | 全能总分 (13) | Elo (0–100%) | 精彩回放 |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 | 54.8% | [链球 18.72m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 | 51.4% | [链球 17.01m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 | 49.6% | [跳高 1.44m](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 | 25.3% | [场地自行车 6.90s](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 | 70.0% | [链球 14.82m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

各项目成绩见 [leaderboard.md](leaderboard.md)；交互式 Waffle/Pareto 图表与数据导出见 [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/)。

## 快速开始

使用 Harbor 和 Docker 跑一次跳远参考策略。

```sh
uv tool install harbor
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

要让智能体跑完 19 个任务，使用 `harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>`。[Harbor Hub](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) · [数据集清单](../harbor_tasks/dataset.toml)

也可以安装 Python CLI，在本机验证内置跳远基线。[PyPI](https://pypi.org/project/olympicbench/)

```sh
pip install olympicbench
olympics list
olympics verify --event long_jump
```

使用 `olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated` 评测自己的策略。环境要求、源码开发、无头渲染、Docker 与真实传感器困难模式见完整指南。[中文指南](guide.zh-CN.md#快速开始) · [英文指南](quickstart.md)

## 计分

每次尝试的原始成绩（米、秒或分）在奖牌锚点之间线性换算为奥运积分：铜牌 400、银牌 650、金牌 850、世界纪录锚点 1000（最高外推到 1200）。项目取 5 个种子中最好的有效尝试；得分 ≥650、至少 3/5 次有效且无完整性违规即算通过（`reward = 1`）。完整规则见 [scoring-rules.md](scoring-rules.md)，19 项目基线校准与人类纪录对比见 [SCORING.md](SCORING.md)。

## 观看回放

在 [olympicbench.com/watch](https://olympicbench.com/watch/) 的 WebGPU 转播回放器中同场对比全部 5 位参赛者（[全部回放链接](replays.md)），或使用仓库内置的 80 个 `.olyr` 回放文件（`web/public/replays/`）在本地启动：

```sh
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

## 贡献

欢迎贡献新项目、策略、分数和回放：见 [CONTRIBUTING.md](../CONTRIBUTING.md) 或提交 [GitHub issue](https://github.com/reacher-z/OlympicBench/issues)。

## 引用

```bibtex
@misc{olympicbench2026,
  title  = {OlympicBench: Can Agents Win Olympic Events?},
  author = {{OlympicBench contributors}},
  year   = {2026},
  url    = {https://github.com/reacher-z/OlympicBench}
}
```

GitHub 的 “Cite this repository” 按钮读取的是 [CITATION.cff](../CITATION.cff) 中的同一条目。

## 许可证

代码：[Apache License 2.0](../LICENSE)。`assets/menagerie/unitree_g1/` 中的 Unitree G1 模型文件：BSD-3-Clause（[LICENSE](../assets/menagerie/unitree_g1/LICENSE)）。第三方网页资源：[web/ASSETS.md](../web/ASSETS.md)。

## Star History

<a href="https://star-history.com/#reacher-z/OlympicBench&Date"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date&theme=dark">
  <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date" width="600">
</picture></a>
