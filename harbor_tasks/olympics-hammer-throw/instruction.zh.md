# 链球（`hammer_throw`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）**，在半径 `0.85 m` 的投掷圈内挥动并释放 G1 比例多节柔性链球（三角形握柄 + 5 节总长 `0.65 m` 阻尼球铰柔性钢链 + 质量 `1.10 kg`、半径 `0.052 m` 重质球头），将链球投向官方 `34.92°`（`±17.46°`）有效扇形落地区，追求最远有效投掷距离。

## 观测与动作空间
- **动作空间（44 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad）。
  - `action[43]`：松手释放指令 `[0, 1]`，大于 `0.5` 时解除右手腕与 `hammer_handle` 的焊接约束（单次生效）。
- **观测空间**：标准 G1 本体感知 + 链球球头与握柄位置/速度（`hammer_head_pos`、`hammer_head_vel`、`hammer_handle_pos`、`hammer_handle_vel`）、链条方向单位向量（`wire_dir`）、释放状态、投掷圈半径与 3D 风速传感器（`wind`）。

## 器械与物理特性
- **多节铰接链球**：握柄通过 5 节 `0.13 m` 细长柔性链节与调优阻尼球铰连接至重质球头，真实呈现离心力拉扯与挥鞭动力学。
- **空气动力学**：出手后对 `hammer_head` 施加基于 3D `WindField` 的二次空气阻力（`ProjectileAeroHook`）。

## 规则与犯规判定
1. **`CIRCLE_FOUL` / `CIRCLE_FALL_FOUL`**：出手前及出手后 `0.65 s` 缓冲期内，双脚（`z < 0.08 m`）或倒地躯干（`z < 0.35 m`）不得触及 `r > 0.87 m` 投掷圈外地面。
2. **`SECTOR_FOUL`**：出手后 `hammer_head` 首次触地落点必须满足 `x > 0.85 m` 且 `|atan2(y, x)| <= 17.46°`。
3. **`NO_RELEASE` / `NO_IMPACT`**：必须在 `8.0 s` 内完成释放并落地。

## 评分方式
- **原始指标**：`hammer_head` 首次落点距投掷圈边缘的水平距离 `hypot(x, y) - 0.85`（米，越大越好）。
- **奖牌基准**：铜牌 `4.0 m`（400 分）、银牌 `7.5 m`（650 分）、金牌 `11.0 m`（850 分）、世界纪录锚点 `16.5 m`（1000 分）。
- **评测赛制**：在 5 组种子（1 名义 + 4 风速/初始姿态微扰）上取最佳有效成绩。

---

## 交付物与 Harbor / Terminal-Bench 4.0 评测契约

1. 请在 **`/app/policy.py`** 中实现 **`SubmittedPolicy(AthletePolicy)`**（继承 `olympics.sdk.AthletePolicy`，实现 `reset(self, meta)` 与 `act(self, obs) -> np.ndarray`）。
2. `/app/starter_policy.py` 提供了可运行的起步模板，可使用本地名义种子评测脚本自测（支持导出关键帧截图排查步态/摔倒原因）：
   ```bash
   python3 /app/public_eval.py /app/policy.py
   # 可选：导出 6 张关键帧 PNG 用于视觉调试
   python3 /app/public_eval.py /app/policy.py --keyframes /app/debug_frames --camera side
   ```
3. **评测标准**：
   - 离线验证器在**独立隔离进程**中加载 `/app/policy.py:SubmittedPolicy`，只传入合法观测 `obs` 和 `meta`。
   - 共评测 **5 组种子**（1 组名义种子 `0` + 4 组留出扰动种子）。
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`7.5 m`，越高越好，`>= 650` 奥运分）。
   - **奖牌标定**：铜牌 `4.0 m` (400分) / 银牌 `7.5 m` (650分) / 金牌 `11.0 m` (850分) / 破纪录 `16.5 m` (1000分)。
