# 铁饼（`discus_throw`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）**，在带有后侧安全护笼、半径 `1.00 m` 的混凝土投掷圈内，将 `0.70 kg` G1 比例铁饼（半径 `0.085 m`，半厚 `0.014 m`）投向官方 `34.92°` 有效扇形落地区（`±17.46°`，延伸至 `35 m`），追求最远有效投掷距离。

## 空气动力学与旋转稳定
出手后铁饼受确定性三维风场（`WindField`）与轴对称圆盘气动模型（`ProjectileAeroHook` 与陀螺旋转稳定）作用：
- 水平切风姿态阻力极低（`cd ≈ 0.12`），翻滚迎风时阻力骤增（`cd ≈ 1.15`）。
- 翼型升力（`cl_alpha`）、旋转马格努斯效应（`spin_lift_coeff`）与陀螺稳定性共同作用，高转速平飞出手可显著延长滑翔距离。

## 观测与动作空间
- **动作空间（44 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad）。
  - `action[43]`：松手释放指令 `[0, 1]`，大于 `0.5` 时释放铁饼（单次生效）。
- **观测空间**：标准 G1 本体感知 + 铁饼位置/线速度/角速度/法向量（`discus_pos`、`discus_vel`、`discus_angvel`、`discus_normal`）、释放状态、投掷圈半径与风速传感器。

## 规则与犯规判定
1. **`CIRCLE_FOUL` / `CIRCLE_FALL_FOUL`**：出手前及出手后 `0.65 s` 稳定窗口内，双脚或倒地躯干不得触及 `r > 1.02 m` 投掷圈外地面。
2. **`SECTOR_FOUL`**：铁饼首次落点必须满足 `x > 1.00 m` 且 `|atan2(y, x)| <= 17.46°`。
3. **`NO_RELEASE` / `NO_IMPACT`**：必须在 `7.0 s` 内完成释放并落地。

## 评分方式
- **原始指标**：首次落点距投掷圈前沿的水平距离 `hypot(x, y) - 1.00`（米，越大越好）。
- **奖牌标准**：铜牌 `2.0 m`、银牌 `6.0 m`、金牌 `11.5 m`、世界纪录锚点 `52.9 m`。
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
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`6.0 m`，越高越好，`>= 650` 奥运分）。
   - **奖牌标定**：铜牌 `2.0 m` (400分) / 银牌 `6.0 m` (650分) / 金牌 `11.5 m` (850分) / 破纪录 `52.9 m` (1000分)。
