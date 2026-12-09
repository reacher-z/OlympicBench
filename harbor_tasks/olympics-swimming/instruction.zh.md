# 25 米自由泳（`swimming`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）**，在 `z = 1.40 m` 水面附近水平俯卧出发（`x = 0.80 m`），以最短时间游完 **25.0 m** 短池自由泳并触碰终点电子触板（`x = 25.0 m`）。

## 观测与动作空间
- **动作空间（43 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad，含 12 腿部 + 3 腰部 + 14 手臂 + 14 灵巧手关节）。
- **观测空间（`dict[str, np.ndarray]`）**：
  - 标准 G1 本体感知（`time`、`root_pos`、`root_quat`、`root_linvel`、`root_angvel`、`joint_pos`、`joint_vel`、`pelvis_pos`、`torso_pos`、`torso_xmat`、`left_foot_pos`、`right_foot_pos`、`left_palm_pos`、`right_palm_pos`、`imu_sensors`）。
  - 项目传感器：`head_pos`、`distance_to_finish`、`lane_offset_y`、`lane_half_width`、`water_surface_z`、`pool_current`、`pool_length`。

## 水动力学物理
- 泳池长 `25.0 m`（`x ∈ [0.0, 25.0] m`），泳道宽 `2.5 m`（`y ∈ [-1.25, +1.25] m`），水面高度 `z = 1.40 m`，池底 `z = 0.0 m`。
- 通过 `HydrodynamicsHook` 施加真实浮力、流阻与确定性微弱水流扰动（`pool_current`），并结合前臂/手掌划水阻力（水下划水产生推力、水面移臂零阻力）与下肢打腿推进力学。

## 规则与犯规判定
1. **`LANE_FOUL`（越道犯规）**：触壁前身体越出 `2.5 m` 泳道边界（`|y| > 1.25 m`）。
2. **`BOTTOM_WALK_FOUL`（触底走步犯规）**：身体任意部位下沉至 `z < 0.25 m` 触碰或蹬踩池底。
3. **`DNF`（未完赛）**：未能在 `45.0 s` 时限内以任一手掌、头部或躯干触碰 `x >= 25.0 m` 终点触板。

## 评分方式
- **原始指标**：完赛用时（秒 `s`，**越低越好**）。
- **奖牌阈值**：铜牌 `<= 26.5 s`（`400 分`）、银牌 `<= 20.5 s`（`650 分`）、金牌 `<= 17.5 s`（`850 分`）、世界纪录锚点 `10.44 s`（`1000 分`）。
- **评测赛制**：在 5 组种子（1 名义 + 4 水流及出发姿态微扰）上取最佳有效成绩。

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
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`20.5 s`，越低越好，`>= 650` 奥运分）。
   - **奖牌标定**：铜牌 `26.5 s` (400分) / 银牌 `20.5 s` (650分) / 金牌 `17.5 s` (850分) / 破纪录 `10.44 s` (1000分)。
