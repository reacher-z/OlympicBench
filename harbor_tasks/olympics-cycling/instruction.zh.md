# 场地自行车计时赛（`cycling`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）** 骑行在按 G1 比例打造的真实多关节奥运场地自行车上，在 `3.0 m` 宽（`y ∈ [-1.5, +1.5] m`）的 `60.0 m` 直线赛道上完成静止起步计时冲刺，以最短有效用时冲过 `x = 60.0 m` 终点门。

## 物理与器材
- **真实 3D 多关节场地自行车（车体零作动器）**：
  - 包含车架 `bike_frame`（自由关节，约 `6.0 kg`）、前叉与车把 `bike_fork`（`72°` 头管倾角与正前叉拖曳距）、前后橡胶轮胎车轮 `rear_wheel` / `front_wheel`（半径 `0.27 m`）以及牙盘曲柄 `bike_crank`（曲柄长 `0.115 m`，左右自锁脚踏）。
  - 死飞链条传动（`rear_wheel_joint = 2.8 × crank_joint`）：全部前进动力完全来自 G1 双腿踩踏曲柄所传递的真实力矩。
  - 通过合法的座垫绑定、脚踏连接与握把连接，使 G1 双腿踩踏发力、双臂推拉车把转向、3 自由度腰部完成重心调整与低风阻伏趴姿态。
- **空气动力学与风场**：
  - 随种子变化的确定性顺/逆风与侧风（`WindField`），并通过 `ProjectileAeroHook` 对车架和躯干施加二次空气阻力；躯干前倾伏趴可真实降低迎风阻力，提高极速。

## 观测与动作空间
- **动作空间（43 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad）。
- **观测空间**：标准 G1 本体感知 + 自行车位姿与速度（`bike_pos`、`bike_quat`、`bike_linvel`、`bike_angvel`、`bike_rpy`、`bike_roll_rate`）、曲柄/车把/前后轮状态（`crank_angle`、`crank_vel`、`steer_angle`、`steer_vel`、`rear_wheel_vel`、`front_wheel_vel`）、距终点距离 `distance_to_finish`、赛道半宽 `lane_half_width` 与风速传感器 `wind`。

## 规则与犯规判定
1. **`CRASH_FOUL`**：车身侧倾角超过 `±55°` 或躯干高度低于 `0.35 m` 触地摔车。
2. **`TRACK_BOUNDS_FOUL`**：偏离赛道边界（`|y| > 1.55 m`）。
3. **`DNF`**：未在 `35.0 s` 限时内冲过 `x = 60.0 m` 终点线。

## 评分方式
- **原始指标**：完赛时间（秒 `s`，**越短越好**）。
- **奖牌阈值**：铜牌 `≤ 13.0 s`（400 分）、银牌 `≤ 9.2 s`（650 分）、金牌 `≤ 7.2 s`（850 分）、世界纪录基准 `5.2 s`（1000 分）。
- **评测赛制**：在 5 组种子（1 名义 + 4 风场与初始姿态微扰）上取最快有效完赛成绩。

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
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`9.2 s`，越低越好，`>= 650` 奥运分）。
   - **奖牌标定**：铜牌 `13.0 s` (400分) / 银牌 `9.2 s` (650分) / 金牌 `7.2 s` (850分) / 破纪录 `5.2 s` (1000分)。
