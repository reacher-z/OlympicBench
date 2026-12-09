# 铅球（`shot_put`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）**，在半径 `0.85 m` 的投掷圈内将 `1.80 kg` G1 比例铅球推向官方 `34.92°` 有效扇形落地区，追求最远有效投掷距离。

## 观测与动作空间
- **动作空间（44 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad）。
  - `action[43]`：松手释放指令 `[0, 1]`，大于 `0.5` 时释放铅球（单次生效）。
- **观测空间**：标准 G1 本体感知 + 铅球位置/速度、释放状态、投掷圈半径与风速传感器。

## 规则与犯规判定
1. **`CIRCLE_FOUL` / `CIRCLE_FALL_FOUL`**：出手前及出手后 `0.65 s` 缓冲期内，双脚或倒地躯干不得触及投掷圈外地面。
2. **`SECTOR_FOUL`**：铅球首次落点必须超过 `x > 0.85 m` 且位于 `+X` 轴左右 `±17.46°` 扇区内。
3. **`NO_RELEASE` / `NO_IMPACT`**：必须在 `6.0 s` 内完成释放并落地。

## 评分方式
- **原始指标**：首次落点距投掷圈前沿的水平距离（米）。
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
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`3.0 m`，越高越好，`>= 650` 奥运分）。
   - **奖牌标定**：铜牌 `1.5 m` (400分) / 银牌 `3.0 m` (650分) / 金牌 `4.8 m` (850分) / 破纪录 `16.5 m` (1000分)。
