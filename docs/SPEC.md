# cowork_meet_ab 数据契约与数学规格

## 1. 请求与分桶契约 (`room_req_router`)
- **输入规范化**：
  - `attendee_count`：经 NFKC 归一与正整数提取，合法区间 `[1, 500]`；越界或非法格式标记 `CAPACITY_OUT_OF_RANGE` / `INVALID_ATTENDEE_COUNT` 并置 `valid=False`。
  - `duration_minutes`：合法区间 `[15, 480]`，非 15 分钟整数倍时对齐至最近 15 分钟粒度并附 `DURATION_ROUNDED_TO_15M`。
  - `projection_mode`：映射至 `none` / `hdmi_screen` / `wireless_cast` / `dual_4k_vc`；当 `video_conf_required=True` 且投影为 `none` 时自动升档至 `dual_4k_vc`。
- **确定性分桶**：
  - `bucket = int.from_bytes(sha256(f"{salt}|{layer_id}|{entity_key}")[:8], "big") % total_buckets`，默认 `total_buckets = 1000`。

## 2. 互斥仲裁与半开时间窗 (`space_mutex_matrix`)
- **优先级排序键**：`(PRIORITY_TIER_RANK[tier], -priority_weight, layer_id, rule_id)`，其中：
  - `EMERGENCY_FREEZE = 0`
  - `MUTEX_DOMAIN_EXCLUSIVE = 1`
  - `ORTHOGONAL_LAYER = 2`
  - `BASELINE_FALLBACK = 3`
- **封停范围（scoped freeze）**：`EMERGENCY_FREEZE` 规则可携带 `freeze_target_experiment_id`。携带时只封停同 `(layer_id, mutex_domain)` 内该实验的规则，其它互斥域与正交层实验继续运行；未携带时为全局急停，压制全部命中规则。
- **回切封停窗口**：回切注入的封停规则继承失败实验自身的 `start_utc` / `end_utc` 与 `bucket_start` / `bucket_end`，不额外延长生命周期。窗口结束后该封停规则按半开区间自然失效，分流对当时的在册规则重新计算。
- **半开区间约束**：规则生效需满足 `start_epoch_utc <= query_epoch_utc < end_epoch_utc` 且 `bucket_start <= bucket < bucket_end`。同 `(layer_id, mutex_domain)` 内两条规则当且仅当 `max(s1, s2) < min(e1, e2)` 且 `max(b1_start, b2_start) < min(b1_end, b2_end)` 时判定 `TIME_WINDOW_OVERLAP`。

## 3. SRM 卡方检验与 Welford 方差 (`srm_traffic_probe`)
- **Pearson 卡方统计量**：$\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}$，其中 $E_i = N \cdot \frac{r_i}{\sum_j r_j}$；自由度 $df = k - 1$，通过正则化上尾不完全 Gamma 函数 $Q(df/2, \chi^2/2)$ 精确求解 $p$ 值。
- **单趟 Welford 更新**：
  - $\delta_n = x_n - \mu_{n-1}$，$\mu_n = \mu_{n-1} + \delta_n / n$，$M_{2,n} = M_{2,n-1} + \delta_n (x_n - \mu_n)$。
  - 样本标准差 $\sigma = \sqrt{\max(0, M_2 / (n - 1)) + \varepsilon}$，当 $M_2 / (n - 1) \le 10^{-15}$ 时判定 `ZERO_VARIANCE_METRIC` 并安全输出 `z_score = 0.0`。

## 4. 平移 LogSumExp、Wilson 区间与 Helmholtz 自由能 (`room_uplift_eval`, `room_guard_eval`)
- **平移 LogSumExp**：$\text{LSE}(x) = m + \ln\sum_i \exp(x_i - m)$，$m = \max_i x_i$；相对 60 位 `Decimal` 基线最大误差 `< 1e-6`。
- **Wilson 95% 置信区间**：对 `total == 0` 短路返回 `(0.0, 0.0, 0.0)`；零转化对照组输出 `relative_uplift = None` 与 `ZERO_CONVERSION_CONTROL`。
- **Helmholtz 自由能**：$F(x; T) = -T \cdot \text{LSE}(x / T)$，当 $F(x; T) > \tau_{\text{energy}}$ 时标记 `HIGH_FREE_ENERGY_OOD` 并隔离至基线。

## 5. 事务乐观锁与台账快照 (`meet_exp_registry`, `cowork_ab_ledger`)
- **乐观锁**：`BEGIN IMMEDIATE` 下校验 `expected_version == active_version`，失配抛 `StaleRevisionError`（HTTP 409）。
- **回切合成**：回切以当前在册版本为底，而不是整块覆盖为旧目标版本。目标版本中仍在册的规则恢复为目标属性；回切前已发布的新增无关规则继续生效；目标版本中已下线（当前在册缺失）的规则不会因回切复活接单；上一轮回切遗留的封停规则先被清除，再按需注入本轮唯一封停规则。
- **哈希链与原子导出**：每条凭证以 `GENESIS_HASH = "0" * 64` 起链计算 `sha256(canonical_json)`；导出经同目录临时文件 `fsync` 后通过 `os.replace` 原子替换目标文件。
