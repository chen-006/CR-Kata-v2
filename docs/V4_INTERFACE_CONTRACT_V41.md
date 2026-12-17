# CR-Kata-v2 Frozen Engineering & Interface Contract (`V4_INTERFACE_CONTRACT v4.1`)

> **版本说明**  本文保留早期 v4.1 技术契约，供查阅字段、特征和 Oracle 通道。已去掉内部工程路径与分工。
> 实测请以 [Schema 4.2](OBSERVER_ABI_4.md)、[C 头文件](../engine/include/crsim/sim_capi_v2.h) 和 [本包推理代码](../runtime/apex18m_torch.py) 为准。
> 本包使用 `cr_clean_7way_v1`、联合七动作和 `cap_tile=10.0`。第 4.5 节旧结构体、第 5–7 节早期网络、训练及验收方案仅供历史对照，不能直接用于本权重。

## 1. 几何常量

### 1.1 单局接入

[最小示例](../README.md) 使用单席公开 H1 接口。第 2、3 节可查观测字段，第 4.2 节可查 16 个通道的含义。

### 1.2 冻结批量与硬件几何常量

| 常量名 | TPU `v5e-4` 生产值 | CPU-4 单测值 | 精确说明 |
|---|---:|---:|---|
| `NUM_CHIPS` (`C`) | `4` | `4` | 4 芯数据并行；`N_ENVS % 4 == 0` 且 `E` 为偶数（单组覆盖全路径用 `E=4`，最小冒烟 `E=2`） |
| `ENVS_PER_CHIP` (`E`) | `128` | `2` / `4` | 单环境组 `512` 并发局；双环境组异步乒乓 `2 × 512 = 1,024` 并发局 |
| `SEATS_PER_ENV` | `2` | `2` | 物理蓝 (`s=0`) / 红 (`s=1`)；`SEATS_PER_CHIP = 2 * E = 256` |
| `SP_ENVS_PER_CHIP` (`Q`) | `64` (`E // 2`) | `1` / `2` | 逻辑行 `j ∈ [0, Q)` 为 SP（双席学习），`j ∈ [Q, E)` 为非 SP（单席学习、单席冻结） |
| `LEARNERS_PER_CHIP` (`L`) | `192` (`E + Q`) | `3` / `6` | 逻辑席 `r ∈ [0, L)` 全部为学习席（75%） |
| `FROZEN_PER_CHIP` (`S`) | `64` (`2*E - L`) | `1` / `2` | 逻辑席 `r ∈ [L, 2*E)` 全部为冻结对手席（25%） |
| `ROLLOUT_TICKS` (`T`) | `128` (`64 / bank`) | `2` / `4` | 每更新提交学习席决策 `4 × L × T = 98,304`（`65,536` 环境步） |
| `ACTOR_MACRO_TICKS` (`K`) | `16` | `2` | 每更新 `T/K = 8` 个 Actor 宏微批（芯内 `lax.scan` 16 步 × `B=192`）；Critic 每次 `K/2 = 8` 步 × `B=128` 对 |
| `DECISION_TICKS` | `5` | `5` | `20 Hz` 引擎，`5 ticks = 0.25 s / 决策` |
| `BOARD_H, BOARD_W, N_TILES` | `32, 18, 576` | `32, 18, 576` | 引擎坐标 `x ∈ [0, 18000]`, `y ∈ [0, 32000]`（1 格 = 1000 单位） |
| `STRIDE_U32` | `3712` | `3712` | 单席核心包 **`14,848 B`**（`232 × 64B` 严格缓存行对齐） |
| `ORACLE_U32_PER_SEAT` | `9216` | `9216` | `4 × 576 × 4 uint32` = **`36,864 B / seat`**（`ORACLE_U32_PER_CARD = 2304 = 9,216 B`） |

---

## 2. `packed_u32[3712]` 逐 Word 二进制线格式规范

### 2.1 精确 Word 偏移总表（小端序 `uint32`，基址须 64B 对齐，零空洞）

| Word 区间 (`uint32`) | 字数 | 字节偏移 | 归属权限 | 精确位布局与语义 |
|---|---:|---|---|---|
| `[0 .. 23]` | `24` | `0 .. 95` | 公开 (Actor+Critic) | **24 个决策 Token 头**：`0`=glob、`1..4`=hand4、`5..8`=queue4（尾 3 牌规范排序）、`9..10`=ability2、`11..14`=own_pending4、`15..22`=opp_cycle8、`23`=deck_meta |
| `[24 .. 39]` | `16` | `96 .. 159` | 公开 (Actor+Critic) | **16 个 `opp_recent` 事件头**（最新优先 `rank=0..15`，零截断） |
| `[40 .. 87]` | `48` | `160 .. 351` | 公开 (Actor+Critic) | **48 个盘面实体头**：`40..45`=固定 6 塔 `[own_L, own_R, own_K, opp_L, opp_R, opp_K]`、`46..87`=42 个聚合后非塔实体 |
| `[88 .. 103]` | `16` | `352 .. 415` | **特权 (仅 Critic!)** | **16 个特权槽头**：`88..91`=opp_hand4、`92..95`=opp_queue4（真序）、`96..99`=opp_pending4、`100`=priv_global、`101..103`=reserved (`0`)。**部署态清零；Actor 严禁索引！** |
| `[104 .. 175]` | `72` | `416 .. 703` | 公开 | **位打包合法落点掩码**：`4 × 18` words = `2,304` bits。手牌 `h∈[0,3]` 格 `t∈[0,575]` 位于 `w[104 + 18*h + (t>>5)]` 第 `(t & 31)` 位。**偶宽手牌强制清零 `t % 18 == 0` 且 `t / 18 == 0`！** |
| `[176]` | `1` | `704 .. 707` | 公开 | **动作与状态位标志**（见 §2.2 逐位定义） |
| `[177]` | `1` | `708 .. 711` | 公开 | `tick`（`uint32`，观察时刻引擎 tick） |
| `[178]` | `1` | `712 .. 715` | 公开 | **对局与 Ghost 配置标志**：`bit0`=overtime、`bit1`=tiebreak、`bit2`=phys_ghost_valid、`bit3`=ability_ghost_enabled、`bits[4..5]`=ghost_idle_mode (`0/1/2`)、`bits[8..15]`=ghost_horizon_H (`0/20/60/80/120`)、`bit16`=public_ghost_fault、其余 `0` |
| `[179 .. 184]` | `6` | `716 .. 739` | 公开 | 6 座塔当前整数 HP（自视角 `[own_L, own_R, own_K, opp_L, opp_R, opp_K]`，`uint32`，`max(0, hp)`）；*注：PBRS 跨步结算须用 `CrSimV4Out` 独立 FP32 `prev/curr_towers_hp`，禁止误读自动重置后的 `w[179..184]`！* |
| `[185]` | `1` | `740 .. 743` | 公开 | `true_own_pending_count`（`uint32`，未截断真实己方待执行指令数） |
| `[186 .. 191]` | `6` | `744 .. 767` | 公开 | 保留字，恒写 `0` |
| `[192 .. 239]` | `48` | `768 .. 959` | 公开 | 48 实体 `t=0` 精确坐标：`uint32(sx) | (uint32(sy) << 16)`，空槽/越界写 `0xFFFFFFFF` |
| `[240 .. 287]` | `48` | `960 .. 1151` | 公开 | 48 实体 `t+20` Ghost 精确坐标（`H=0` 回填 `t=0`；消失/越界写 `0xFFFFFFFF`） |
| `[288 .. 335]` | `48` | `1152 .. 1343` | 公开 | 48 实体 `t+min(60, H)` Ghost 精确坐标（`H=20` 同 `t+20`，`H=0` 同 `t=0`；消失/越界写 `0xFFFFFFFF`） |
| `[336 .. 365]` | `30` | `1344 .. 1463` | 公开 | **`aux_xy[30]` 非实体公开精确坐标**：`336..337`=ability[0..1]、`338..341`=own_pending[0..3]、`342..349`=opp_cycle[0..7]、`350..365`=opp_recent[0..15]；无效写 `0xFFFFFFFF` |
| `[366 .. 367]` | `2` | `1464 .. 1471` | 公开 | 对齐保留字，恒写 `0xFFFFFFFF` |
| `[368 .. 371]` | `4` | `1472 .. 1487` | **特权 (仅 Critic!)** | **`opp_pending[0..3]` 精确坐标**（自视角；部署态恒写 `0xFFFFFFFF`；Actor 严禁读！） |
| `[372 .. 383]` | `12` | `1488 .. 1535` | **特权 / 对齐** | 对齐保留字，恒写 `0xFFFFFFFF`（`384 × 4 = 1,536 B = 24 × 64B`） |
| `[384 .. 3199]` | `2816` | `1536 .. 12799` | 公开 (Actor+Critic) | **Token `0..87` 动态 BF16 特征**（`88 × 32 uint32 = 88 × 64 BF16`） |
| `[3200 .. 3711]` | `512` | `12800 .. 14847` | **特权 (仅 Critic!)** | **Token `88..103` 动态 BF16 特征**（`16 × 32 uint32 = 16 × 64 BF16`；部署态清零；Actor 严禁索引！） |

### 2.2 Token 头位域、`w[176]` 位域与词表映射规则（严禁 `card_id + 1`！）

1. **Token 头 `h[t]` (`t ∈ [0, 103]`) 逐位格式**：
   - `bits[15:0]`：`vocab_id`（`uint16`，见下表；无效槽恒 `0`）
   - `bit[16]`：`valid`（`0` 或 `1`；无效槽整个头与 64 维动态列均恒 `0`）
   - `bits[23:17]`：`spatial_flags`（7 bit 诊断/辅助标志，**学习层禁止直读符号位**）：`bit17=x_valid`, `bit18=(sx>9000)`, `bit19=aim_valid`, `bit20=(aim_sx>9000)`, `bit21=(vx!=0)`, `bit22=(vx>0)`, `bit23=0`
   - `bits[31:24]`：`target_plus1`（仅实体槽 `t ∈ [40, 87]` 有效：`0`=无目标/目标未入选/混合目标，`1..48`=目标位于局部实体槽 `j = target_plus1 - 1`；非实体槽恒 `0`）
2. **统一 2,048 词表空间（原生 1-based，绝不 `+1`！）**：
   - `0`：PAD / 无效（静态全零）
   - `1 .. 124`：124 张基础卡（含 `123=Mirror`, `124=MergeMaiden`）
   - `125 .. 170`：46 张活跃 Evo（含 `126=ArcherQueen_EV1`，安全构筑补入基卡 `114` 的 Evo 槽）
   - `171 .. 189`：19 张 Hero（18 活跃 + `189=GiantBuffer_hero`）
   - `190 .. 224`：35 项活跃 Champion/Hero 技能
   - `225 .. 228`：4 种辅助塔兵（`225=Princess`, `226=Cannoneer`, `227=DaggerDuchess`, `228=Chef`）
   - `229 .. 230`：**`MergeMaiden_low`（3 费地面）与 `MergeMaiden_high`（6 费空中）静态专用行**（仅作 `STATIC_TAB` 查表索引 `static_idx`，Token 嵌入 `h[t] & 0xFFFF` 仍保持 `124`！）
   - `231 .. 255`：保留全零
   - `256`：保留全零（**硬规**：`entity_v2_id == 0` 映射为 `0`，**严禁**写 `256`！）
   - `257 .. 1020`：764 个 Unit 实体（`256 + 1 .. 256 + 764`）
   - `1021 .. 1404`：384 个 Projectile 实体（`256 + 765 .. 256 + 1148`）
   - `1405 .. 1703`：299 个 AreaEffect 实体（`256 + 1149 .. 256 + 1447`）
   - `1704 .. 1791`：实体扩展保留全零
   - `1792 / 1793 / 1794`：专用结构 Token ID（`h[0]=1792` Global、`h[23]=1793` DeckMeta、`h[100]=1794` PrivGlobal，可学习 `id_tab` 嵌入、静态行全零）
   - `1795 .. 2047`：保留全零；禁止任何越界索引或隐式 clip。
3. **`w[176]` 逐位定义（整数精确阈值，杜绝浮点误差）**：
   - `bits[0..5]`：`legal_action_mask[1..6]`（4 手牌 + 2 技能；手牌合法要求 `hand_valid && slot_legal && popcnt(tile_mask) > 0`）
   - `bits[6..7]`：`0`
   - `bits[8..11]`：`hand_is_even[0..3]`（由引擎解析后的最终部署实体 `is_even_footprint_building(deploy_card(mask_cid))` 决定，严格覆盖 `Mirror`！）
   - `bits[12..15]`：`hand_is_spell[0..3]`（由解析后的卡牌描述符 `card_desc[drow, 0] > 0.5` 决定）
   - `bit[16]`：`idle_cap_elig` = `(10LL * free_elixir_units >= 98LL * ELIXIR_SCALE) && (true_own_pending_count == 0)`
   - `bit[17]`：`high_elixir_gate_elig` = `(10LL * free_elixir_units >= 75LL * ELIXIR_SCALE) && (true_own_pending_count == 0) && any_card_legal`
   - `bit[18]`：`ghost_dropped`（`1` 表示训练期 5% PhysGhost-Dropout 激活且该席 Ghost 已回填 `t=0`；部署态恒 `0`）
   - `bit[19]`：`full_guard_elig` = `(20LL * free_elixir_units >= 193LL * ELIXIR_SCALE) && any_opt_legal`（即 `free >= 9.65` 且存在任意合法手牌或技能）
   - `bits[20..31]`：`0`
4. **BF16 编码规则**：`w[384 + 32*t + (c >> 1)]` 中低 16 位存偶列 `c`，高 16 位存奇列 `c+1`；调用 `f32_to_bf16_rne`（IEEE-754 最近偶数舍入，`-0.0f` 规范化为 `+0.0f`，非有限值报错并在生产防线清零，严禁类型双关别名）。

### 2.3 Z2 动态标量清洗清单、精确坐标打包与 Ghost 消失规则

1. **坐标检查打包 `pack_xy_checked(sx, sy, ok)`**：输入为引擎自视角整数 `(sx, sy)`（或浮点 `lround(xn*18000), lround(yn*32000)`）。**必须先验范围**：若 `!ok || sx < 0 || sx > 18000 || sy < 0 || sy > 32000`，**强制写 `0xFFFFFFFF`**（严禁夹到 `[0, 18000]` 边缘！）；否则写 `uint32(sx) | (uint32(sy) << 16)`。
2. **Ghost 消失槽防护（修 G-A5）**：
   - `ok0  = valid && in_bounds(sx0, sy0)`
   - `ok20 = (H == 0 || ghost_dropped) ? ok0 : (valid && alive20 && in_bounds(sx20, sy20))`
   - `ok60 = (H == 0 || ghost_dropped) ? ok0 : ((H == 20) ? ok20 : (valid && alive60 && in_bounds(sx60, sy60)))`
   - 解包端 `_upxy_centered(w)`：`ok = (w != 0xFFFFFFFF)`, `xc = (w & 0xFFFF) * 0.001 - 9.0`, `yc = (w >> 16) * 0.001`，无效输出 `(-99.0, -99.0)` 且所有 Splat / `pair12` 均严格乘 `ok_tau`（`d20 / d0-d20 / near2` 乘 `ok20_i & ok20_j`）！
3. **强制 Z2 标量清洗清单（C++ 写 BF16 前必执行）**：
   - **`global[64]`（v4.1 冻结 12 组左右公主塔对称对）**：`(16,17), (19,20), (22,23), (25,26), (28,29), (31,32), (34,35), (37,38), (46,47), (48,49), (50,51), (52,53)` 全部替换为 `(min(a,b), max(a,b))`；`gf[40..45]` 在 v4.1 永久冻结为 6 维严格左右对称决胜/倒计时/国王在途/停产标量（无需交换；注：R2B 原型兼容旧 `obs_v3` `t+120` 塔损故交换 14 对，正式 WP1 统一按 v4.1 12 对执行）。
   - **`priv_global[24]`（4 组 GodGhost 公主塔对 + `pg[22]`）**：`(8,9), (11,12), (14,15), (17,18)` 替换为 `(min, max)`；`pg[22]` 替换为 `|pg[22] - 0.5| * 2.0`。
   - **非实体空间 Token**：`ability[7]`, `own_pending[1]`, `opp_cycle[5]`, `opp_recent[1]`, `opp_pending[1]` 在将精确坐标写入 `w[336..371]` 后，标量列均替换为 `pos_ok ? |x_norm - 0.5| * 2.0 : 0.0`。
   - **实体 `entity[48, 64]`**：记 `sgn_x = (sx > 9000) ? +1 : ((sx < 9000) ? -1 : 0)`；`ef[3]` 替换为 `hypot(vx, vy)`，`ef[56]` 写入 `-sgn_x * vx`（朝中心速度，严格偶对称！），`ef[1]` / `ef[36]` / `ef[38]` / `ef[43]` 均替换为各自有效的 `|x_norm - 0.5| * 2.0`（无效写 `0.0`）。

### 2.4 公开队尾 3 张牌 6-Perm 规范排序与 48 槽聚合选槽算法

1. **队尾 3 张牌规范排序（`canonicalize_queue_seat`，BF16 转换前执行）**：
   - `queue[0]`（下一张即将抽到的牌）公开可见，原样保留；
   - `queue[1..3]`（不可知顺位的 3 张尾牌）按确定性全序元组升序排序：
     `key(q) = (invalid, id, form, f[1], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11])`，其中 `invalid = (mask == 0) ? 1 : 0`，严禁使用原始下标打破新字段并列；
   - 同步重排 `ids / forms / mask / feats` 全部字段，对排序后的 `queue[1..3]` 强制清零 `f[0]=0, f[2]=0, f[3]=0`（原槽序与抽牌冷却），无效槽整槽清零；
   - **验收**：对 `queue[1..3]` 全部 `3! = 6` 种置换，生成的公开 `packed_u32` 与 `oracle` 必须逐字节 `0-diff`！
2. **未截断公开 Live 列表先聚合再选 42 非塔实体（修 G-A5）**：
   - 从未截断公开 `holder.live` 出发：先保留全部 6 座塔至槽 `0..5`（即 `packed` Token `40..45`）；
   - 对所有公开投射物，按 `(side, public_cast_key_or_wave_group, proj_row_index, eta_bucket_2t, single_target_or_quantized_aim_cell)` 分组聚合（禁止按相邻槽或全图同种强合并；无可靠施放键时保持细粒度并记录 `overflow`）；组中心采用整数坐标和的最近偶数舍入（保证双镜像逐位对称！），记录组内数量、最早/最晚剩余 tick、范围与去重规则；
   - 剩余非塔候选（全部角色 + 全部 AreaEffect + 聚合后投射物组）按公开优先级（AreaEffect & 攻城/高威胁单位保底 → HP+盾降序 → 确定性公开坐标/ID 序，镜像下与 `min_lex` 一致）选取最多 `42` 槽至 `6..47`（`packed` Token `46..87`），落选计数写入 `deck_meta[26..31]`；
   - 建立全量映射 `(kind, live_id) → local_slot ∈ [0, 47]`（聚合组所有成员映射到同一组槽），再解析每个保留槽的目标（角色 `reference_id` / 弹体 `target_id`）：唯一且命中映射槽 `j` 写 `target_plus1 = j + 1`，未入选写 `0` 且置 `ef[58]=1`，多目标混合写 `0` 且置 `ef[59]=1`。`EffectOracle` 始终遍历**未截断全量公开实体**（含落选单位）！

---

## 3. 三张完整 0 留白 64 列 Schema 总表

### 3.1 表 A：动态实体特征 `[48, 64]`（Token `40..87`，`w[384 + 32*(40+q)]`，col `0..63` 全列冻结）

> **镜像符号记号**：`偶` = 水平反射不变；`洗` = 经 §2.3 清洗后严格偶对称；`塔覆` = 槽 `0..5`（6 座塔）专用覆盖规则。单次 `symlog10(x) = sign(x) * log1p(|x|) / 10.0`。

| Col | 字段名 | 角色 (Unit) 精确公式 | 弹体组 (Proj) / 区域 (AOE) / 塔覆规则 | 单位/范围 | 镜像 |
|---:|---|---|---|---|---|
| **0** | `is_own` | `(side & 1) == s ? 1 : 0` | 全族同 | `{0,1}` | 偶 |
| **1** | `x0_abs` | `|sx0 - 9000| / 9000.0` | 全族同（原始 `sx0` 存 `w[192+q]`） | `[0,1]` | 洗 |
| **2** | `y0_norm` | `sy0 / 32000.0` | 全族同 | `[0,1]` | 偶 |
| **3** | `speed_mag` | `c.is_tower ? 0 : hypot(vx, vy)`（`vx=(sx-psx)/500`, `vy=(sy-psy)/500`） | Proj: `hypot(dir_x, dir_y)` (0/1)；AOE: `0` | `[0,2.83]` | 洗 |
| **4** | `vy_norm` | `c.is_tower ? 0 : clamp((sy-psy)/500, -2, 2)` | Proj: `(ay-sy)/dist`；AOE: `0` | `[-2,2]` | 偶 |
| **5** | `hp_frac` | `hp / max(1, max_hp)` | Proj/AOE: `0` | `[0,2]` | 偶 |
| **6** | `hp_symlog` | `symlog10(hp)` | Proj/AOE: `0` | `[0,1.5]` | 偶 |
| **7** | `shield_frac` | `shield / max(1, max_hp)` | Proj/AOE: `0` | `[0,2]` | 偶 |
| **8** | `shield_symlog` | `symlog10(shield)` | Proj/AOE: `0` | `[0,1.5]` | 偶 |
| **9** | `is_unit` | `1.0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **10** | `is_projectile` | `0.0` | Proj: `1.0`；AOE: `0.0` | `{0,1}` | 偶 |
| **11** | `is_area_effect` | `0.0` | Proj: `0.0`；AOE: `1.0` | `{0,1}` | 偶 |
| **12** | `is_tower` | `c.is_tower ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **13** | `is_building` | `(c.is_tower \|\| c.building) ? 1 : 0`（以 `pu.building` 为唯一真值，修 `FirespiritHut`） | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **14** | `is_air` | `c.air ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **15** | `has_shield` | `(sh > 0 \|\| (flags & has_shield)) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **16** | `is_deploying` | `(DEPLOYING \|\| WAITING_TO_DEPLOY \|\| deploy_cd > 0) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **17** | `is_charging` | `(charged \|\| charging \|\| DASHING \|\| dashing) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **18** | `is_frozen` | `(bstat & FROZEN) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **19** | `is_slowed` | `(bstat & SLOWED) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **20** | `is_raged` | `(bstat & RAGED) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **21** | `is_stunned` | `(bstat & STUNNED) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **22** | `is_invisible` | **【修盲区】** `BUFF_INVISIBLE \|\| (flags&(hidden\|untargetable)) \|\| HideHandler::hidden(Tesla) \|\| SPAWN_PATHFIND \|\| (INGAME_PATHFIND && !visible) \|\| dash_immunity_ms > 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **23** | `is_attacking` | `(ATTACKING \|\| (flags & attacking)) ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **24** | `targeting_tower` | `tgt_tower ? 1 : 0` | Proj: 目标为塔 `1`；AOE: `0` | `{0,1}` | 偶 |
| **25** | `is_active_awake` | 国王塔 `alive && tick>=1 && !inactive`；其他 `alive && !inactive && !deploying` | Proj/AOE: `1.0` | `{0,1}` | 偶 |
| **26** | `deploy_cd_norm` | `clamp(deploy_countdown / 5000.0, 0, 1)` | Proj/AOE: `0.0` | `[0,1]` | 偶 |
| **27** | `atk_phase` | **【修盲区】** `hit_speed_ms > 0 ? ((attack_timer_ms % hit_speed_ms) / hit_speed_ms) : 0`（递增光束不再 0.4s 饱和） | Proj/AOE: `0.0` | `[0,1]` | 偶 |
| **28** | `has_target` | `reference_id != INVALID ? 1 : 0` | Proj: `target_id != INVALID ? 1 : 0`；AOE: `0` | `{0,1}` | 偶 |
| **29** | `dmg_l11_symlog` | `symlog10(max(0, c.damage))`（含递增当前档位伤） | **【修盲区】** Proj: `symlog10(p.damage(tbl))`（318 弹体精确 L11+反弹倍率）；AOE: `symlog10(table_aoe_unit_dmg_l11[row])`（299 AOE 预计算） | `[0,1.5]` | 偶 |
| **30** | `range_norm` | `clamp(u.range / 12000.0, 0, 2)` | Proj: `clamp(pr.proj_range / 12000.0, 0, 2)`；AOE: `0` | `[0,2]` | 偶 |
| **31** | `stat_speed_norm` | `clamp(u.speed / 150.0, 0, 2)` | Proj: `clamp(pr.speed / 1200.0, 0, 2)`；AOE: `0` | `[0,2]` | 偶 |
| **32** | `eff_splash_rad` | **【修盲区】** `clamp(table_unit_eff_splash[unit_id] / 5000.0, 0, 2)`（取 `max(u.area_dmg_r, proj.r, proj.proj_r)`，一次性修全 28 张远程溅射！） | Proj: `clamp(max(pr.r, pr.proj_r)/5000, 0, 2)`；AOE: `clamp(a.radius_now/5000, 0, 2)` | `[0,2]` | 偶 |
| **33** | `life_frac` | `(u.life_time_ms > 0 && c.building) ? hp/mhp : 0` | AOE: `clamp(countdown/life, 0, 1)`；Proj: `0`；**塔覆**：统一移至 `ef[55]`，此处恒 `0.0`（杜绝重复） | `[0,1]` | 偶 |
| **34** | `attacks_air` | `(c.is_tower \|\| table_unit_attacks_air[u]) ? 1 : 0`（含挂载副兵） | Proj: `pr.aoe_to_air`；**【修盲区】** AOE: `table_aoe_hits_air[row]`（修 244 对空 AOE） | `{0,1}` | 偶 |
| **35** | `tgt_bldg_only` | `u.target_only_buildings ? 1 : 0` | Proj/AOE: `0.0` | `{0,1}` | 偶 |
| **36** | `aim_x_abs` | `aim_valid ? |aim_sx - 9000| / 9000.0 : 0` | Proj/AOE 同（AOE 取自身 `x0_abs`） | `[0,1]` | 洗 |
| **37** | `aim_y_norm` | `aim_sy / 32000.0` | Proj/AOE 同 | `[0,1]` | 偶 |
| **38** | `x20_abs` | `ok20 ? |sx20 - 9000| / 9000.0 : 0` | 全族同（`H=0` 回填 `x0_abs`） | `[0,1]` | 洗 |
| **39** | `y20_norm` | `ok20 ? sy20 / 32000.0 : 0` | 全族同 | `[0,1]` | 偶 |
| **40** | `hp20_frac` | `ok20 ? hp20_frac : 0` | Proj/AOE: `0` | `[0,2]` | 偶 |
| **41** | `alive20` | `ok20 ? 1.0 : 0.0` | 全族同 | `{0,1}` | 偶 |
| **42** | `tgt_tw20` | `ok20 ? tgt_tw20 : 0` | Proj/AOE: `0` | `{0,1}` | 偶 |
| **43** | `x60_abs` | `ok60 ? |sx60 - 9000| / 9000.0 : 0`（采样 `t+min(60, H)`） | 全族同 | `[0,1]` | 洗 |
| **44** | `y60_norm` | `ok60 ? sy60 / 32000.0 : 0` | 全族同 | `[0,1]` | 偶 |
| **45** | `hp60_frac` | `ok60 ? hp60_frac : 0` | Proj/AOE: `0` | `[0,2]` | 偶 |
| **46** | `alive60` | `ok60 ? 1.0 : 0.0` | 全族同 | `{0,1}` | 偶 |
| **47** | `tgt_tw60` | `ok60 ? tgt_tw60 : 0` | Proj/AOE: `0` | `{0,1}` | 偶 |
| **48** | `aliveH` | `H>0 && !ghost_dropped ? alive_at_H : 1.0` | 全族同（当 `H=80/120` 记录末时点存活；`H=60` 同 `alive60`） | `{0,1}` | 偶 |
| **49** | `hpH_frac` | `H>0 && !ghost_dropped ? hp_frac_at_H : hp_frac` | Proj/AOE: `0` | `[0,2]` | 偶 |
| **50** | `is_champion` | `u.champion ? 1 : 0` | **塔覆(slot 0..5)**：`tower_dmg_20[q] / 2000.0`（保留每座塔独立左/右真值，供空间塔传播！） | `[0,2]` | 偶 |
| **51** | `is_clone` | `c.is_clone ? 1 : 0` | **塔覆(slot 0..5)**：`tower_dmg_60[q] / 2000.0` | `[0,2]` | 偶 |
| **52** | `z_height_norm` | `clamp(c.z_total() / 5000.0, 0, 2)` | Proj: `clamp(p.z / 5000.0, 0, 2)`；**塔覆**：`tower_dmg_H[q] / 2000.0` | `[0,2]` | 偶 |
| **53** | `attack_count` | `clamp(c.attack_count * 0.1, 0, 2)` | **塔覆(0,1,3,4)**：`tower_hit_eta[q]`（`1 - min(eta,120)/120`，国王塔未知 `-1`） | `[-1,2]` | 偶 |
| **54** | `mass_norm` | `clamp(c.mass / 20.0, 0, 1.5)` | **塔覆(0,1,3,4)**：本席含待执行在途塔伤 `/ 1000.0`（国王塔未知 `-1`） | `[-1,3]` | 偶 |
| **55** | `buff_cnt_norm` | `clamp(c.buffs.count * 0.25, 0, 1)` | **塔覆(0,1,3,4)**：仅公开盘面可见在途塔伤 `/ 1000.0`（国王塔未知 `-1`） | `[-1,3]` | 偶 |
| **56** | `toward_center_vx` | **`-sgn_x * vx`**（`sgn_x ∈ {-1, 0, +1}`，严格 Z2 偶对称！） | Proj: `-sgn_x * dir_x`；AOE/塔: `0.0` | `[-2,2]` | 洗 |
| **57** | `source_card_id` | `ent_card_id / 256.0`（来源 V2 卡牌 ID） | Proj/AOE/塔同 | `[0,1]` | 偶 |
| **58** | `tgt_omitted_or_load` | `bit0` 语义拆分：非塔角色为 `tgt_omitted ? 1.0 : 0.0`（有目标但目标落出 48 槽） | Proj 组: `clamp(group_count / 64.0, 0, 1)`（聚合弹数）；AOE: `clamp(waves / 32.0, 0, 1)` | `[0,1]` | 偶 |
| **59** | `mixed_or_deflect` | `(u.hovering \|\| u.jump_enabled) ? 1.0 : 0.0`（可跨河跳跃/悬浮） | Proj 组: `(mixed_target ? 0.5 : 0) + (is_rolling ? 0.5 : 0)`；**AOE: `ar.deflects_projectiles ? 1.0 : 0.0`（武僧反弹盾！）** | `[0,1]` | 偶 |
| **60** | `load_charge_or_eta` | `u.load_time_ms > 0 ? clamp(1 - load_timer_ms/load_time_ms, 0, 1) : 0`（**电车 4s 充能 0→1**） | Proj 组: `clamp(earliest_rem_ticks / 240.0, 0, 1.5)`；AOE: `clamp(next_wave_rem_ticks / 240.0, 0, 1.5)` | `[0,1.5]` | 偶 |
| **61** | `atk_seq_or_ammo` | `seq_len > 1 ? clamp(attack_sequence_index / (seq_len - 1), 0, 1) : 0`（**地狱递增/武僧三击/小王子**） | Proj 组: `clamp(latest_rem_ticks / 240.0, 0, 1.5)`；**塔覆**：飞刀塔 `burst_ammo / 8.0`、大厨塔 `pancake_prog`、其他 `-1` | `[-1,1.5]` | 偶 |
| **62** | `resource_timer` | 收集器 `collector_timer/mana_gen_ms`；刷兵 `spawn_timer/interval`；渔夫 `1 - special_load/full`；无则 `-1` | Proj: `min(deflections, 2) * 0.5`（武僧反弹次数）；AOE: `ar.cloning ? 1.0 : 0.0`；**塔覆**：下一击装填比 `0..1` | `[-1,1]` | 偶 |
| **63** | `col_rad_or_death` | `clamp(c.collision_radius / 2000.0, 0, 2)`（暴露引擎真实半径：公主 `0.5`, 国王 `0.7`, Xbow/Mortar `0.3`；叠加 `min_range` 见静态表） | Proj: `clamp(spread_radius / 5000.0, 0, 2)`；AOE: `ar.only_own ? 1.0 : 0.0` | `[0,2]` | 偶 |

---

### 3.2 表 B：`STATIC_TAB[2048, 64]`（`float32` 小端序，单次 `symlog10`，严禁二次套用！）

> **唯一来源**：C++ `crsim_v2_static_tables_v4` 从已校验 CRTB 二进制表一次性生成 `2048 × 64 = 131,072` `float32` 并返回 `static_sha256[32]`，Actor 与 Critic 读取同一字节。所有保留行（`0`, `231..256`, `1704..2047`）恒全 `0.0f`。

#### (1) `STATIC_TAB[2048, 64]` 全 64 列逐列精确定义（col `0..63`，0 跳号）

| Col | 卡牌行 (`1..189`, `229..230`) | 技能行 (`190..224`) & 塔兵行 (`225..228`) | 实体三族行：`Unit (257..1020)` / `Proj (1021..1404)` / `AOE (1405..1703)` |
|---:|---|---|---|
| **0** | `mana_cost / 10.0`（MergeMaiden `229=0.3`, `230=0.6`） | 技能: `ab.mana_cost/10`；塔兵: `0` | Unit: `1.0`；Proj: `0.0`；AOE: `0.0` |
| **1** | `is_troop`（以 `pu.building==0 && !is_spell` 为准，修 `FirespiritHut=1`） | `0` | Unit: `u.building ? 1 : 0`；Proj/AOE: `0` |
| **2** | `is_building`（`pu.building && !is_spell`，`FirespiritHut=0`） | 技能: `0`；塔兵: `1.0` | Unit: `(u.air \|\| flying_h>0) ? 1 : 0`；Proj/AOE: `0` |
| **3** | `is_spell`（含 `RageBottle` 亡语类） | `0` | Unit: `(u.king \|\| summoner_tw) ? 1 : 0`；Proj: `0`；**AOE: `1.0`** |
| **4** | `is_even_fp`（`!spell_as_deploy && pu.building && (fp&1)==0`） | `0` | Unit: `u.champion ? 1 : 0`；**Proj: `1.0`**；AOE: `0` |
| **5** | `symlog10(hp_tot_l11)`（遍历 `prim ∪ sec ∪ listed`，过滤 `hp>=500000` `visual_dummy`，修 `ThreeMusketeers` & `Tombstone_hero`） | 塔兵: 支援塔 `symlog10(hp_l11)`（修 4 塔兵空表！） | Unit: `symlog10(hp_l11)`；Proj/AOE: `0` |
| **6** | `symlog10(dmg_l11)`（含多段/子弹/亡语/AOE 解析，修 4 张 `dps=0` 与假伤飞桶） | 塔兵: 支援塔 `symlog10(dmg_l11)` | Unit: `symlog10(shield_l11)`；Proj/AOE: `0` |
| **7** | `symlog10(dps_tot_l11)`（含 `Hunter ×10` 弹片与总单位数） | 塔兵: 支援塔 `symlog10(dps_l11)` | Unit: `symlog10(hp_l11 + shield_l11)`；Proj/AOE: `0` |
| **8** | `clamp(hit_speed_s / 5.0, 0, 2)` | 塔兵: 支援塔 `clamp(hit_s/5, 0, 2)` | Unit/Proj/AOE: 解析后单次 `symlog10(dmg_l11)`（修 318 弹体 & 299 AOE） |
| **9** | `clamp(range_u / 12000.0, 0, 2)` | 塔兵: 支援塔 `clamp(range/12000, 0, 2)` | Unit: `symlog10(dps_l11)`；Proj/AOE: `0` |
| **10** | `clamp(speed_u / 150.0, 0, 2)` | 塔兵: `0` | Unit/Proj/AOE: 解析后 `symlog10(ct_dmg_l11)` |
| **11** | `attacks_air`（含 `prim ∪ sec ∪ listed ∪ 挂载副兵 ∪ 反击`，修 7 张防空卡！） | 塔兵: `1.0` | Unit: `clamp(hit_s/5, 0, 2)`；AOE: `clamp(hit_ms/2000, 0, 2)`；Proj: `0` |
| **12** | `targets_buildings_only` | 塔兵: `0` | Unit: `clamp(load_time_ms / 2000.0, 0, 2)`；Proj/AOE: `0` |
| **13** | `is_air` | 塔兵: `0` | Unit: `clamp(deploy_time_ms / 5000.0, 0, 2)`；Proj/AOE: `0` |
| **14** | `has_splash`（`eff_splash_rad > 0`） | 塔兵: `has_splash` | Unit: `clamp(u.speed/150, 0, 2)`；Proj: `clamp(pr.speed/1200, 0, 2)`；AOE: `0` |
| **15** | `clamp(first_hit_or_deploy_ms / 5000.0, 0, 2)`（含 `hso`/`FirstHitDelay`） | 塔兵: `0` | Unit: `clamp(u.range/12000, 0, 2)`；Proj: `clamp(pr.proj_range/12000, 0, 2)`；AOE: `0` |
| **16** | `log1p(total_cnt) / 3.0`（含全部 `listed_units`） | 塔兵: `0` | Unit: `clamp(u.sight_range / 12000.0, 0, 2)`；Proj/AOE: `0` |
| **17** | `clamp(eff_splash_rad / 5000.0, 0, 2)`（含投射物真实溅射） | 塔兵: 支援塔溅射半径 `/ 5000` | Unit: `clamp(u.collision_radius / 2000.0, 0, 2)`；Proj/AOE: `0` |
| **18** | `symlog10(guaranteed_ct_dmg_l11)`（不把概率召唤普攻计为保证塔伤） | 塔兵: `0` | Unit: `clamp(u.mass / 20.0, 0, 1.5)`；Proj/AOE: `0` |
| **19** | `can_deploy_enemy ? 1 : 0` | 塔兵: `0` | Unit: `clamp(footprint / 4.0, 0, 2)`；Proj/AOE: `0` |
| **20** | `clamp(sight_u / 12000.0, 0, 2)` | 塔兵: 支援塔 `sight/12000` | Unit: `(u.building && (fp&1)==0) ? 1 : 0`；Proj/AOE: `0` |
| **21** | `clamp(col_r / 2000.0, 0, 2)` | 塔兵: `col_r / 2000` (`0.5`) | Unit: `attacks_ground`；Proj: `aoe_to_ground`；AOE: `hits_ground` |
| **22** | `clamp(flight_speed / 1200.0, 0, 2)` | 塔兵: 投射物速 `/ 1200` | Unit: `attacks_air`；Proj: `aoe_to_air`；AOE: `resolved_hits_air`（244 AOE） |
| **23** | **【修盲区】** `is_rolling_spell`（穿透母弹至 `spawn_proj_id`，修 Log/BarbLog/BarbLog_hero/Snowball_EV1） | 塔兵: `0` | Unit: `target_only_buildings`；Proj/AOE: `0` |
| **24** | `is_dot_area`（`life_ms >= 1000`） | 塔兵: `0` | Unit: `target_only_troops`；Proj/AOE: `0` |
| **25** | `form == 1 (Evo)` | 塔兵: `0` | Unit: `eff_splash_rad/5000`（28 远程溅射）；Proj/AOE: `radius/5000` |
| **26** | `form == 2 (Hero)` | 塔兵: `0` | Unit: `eff_splash_rad > 0`；Proj: `pr.radius > 0`；AOE: `1.0` |
| **27** | `clamp(evo_cycles / 2.0, 0, 1.5)` | 塔兵: `0` | Unit: `charge_range > 0`；Proj/AOE: `0` |
| **28** | `has_champion_or_ability`（含 `listed_units` 如 `Goblinstein`） | 技能: `1.0`；塔兵: `0` | Unit: `dash_max_range > 0`；Proj/AOE: `0` |
| **29** | `is_mirror` | 塔兵: `0` | Unit: `(jump_enabled \|\| jump_height>0 \|\| hovering) ? 1 : 0`（9 跳河 + 3 悬浮） |
| **30** | `is_variant`（`MergeMaiden`） | 塔兵: `0` | **【修盲区】** Unit: `symlog10(resolved_death_dmg_l11)`（修全部 27 张亡语卡！） |
| **31** | `rarity_id / 5.0` | 塔兵: `tower_idx / 3.0` | Unit: `death_spawn_count/6`；Proj: `spawn_count/6`；AOE: `spawn_max_count/16` |
| **32** | 复制主战 Unit `row[27]` (`charge`) | 技能: `cooldown_ms/25000`；塔兵: 支援 Unit `row[27]` | Unit: `spawn_number / 6.0`；Proj/AOE: `0` |
| **33** | 复制主战 Unit `row[28]` (`dash`) | 技能: `cast_time_ms/3000`；塔兵: 支援 Unit `row[28]` | Unit: `mana_collect_amount / 2.0`；Proj/AOE: `0` |
| **34** | 复制主战 Unit `row[29]` (`jump/hover`) | 技能: `duration_ms/8000`；塔兵: 支援 Unit `row[29]` | Unit: `mana_on_death_opp / 200.0`；Proj/AOE: `0` |
| **35** | 复制主战 Unit `row[30]` (`death_dmg`) | 技能: `dash_range/10000`；塔兵: 支援 Unit `row[30]` | Unit: `(kamikaze \|\| kamikaze_ms>0) ? 1 : 0`；Proj/AOE: `0` |
| **36** | 复制主战 Unit `row[31]` (`death_spawn`) | 技能: `switch_lanes`；塔兵: 支援 Unit `row[31]` | Unit: `(hides_when_not_atk \|\| hide_ms>0) ? 1 : 0`；Proj/AOE: `0` |
| **37** | 复制主战 Unit `row[32]` (`spawn_num`) | 技能: `resurrect`；塔兵: 支援 Unit `row[32]` | Unit/Proj/AOE: `clamp(pushback / 2000.0, 0, 2)` |
| **38** | 复制主战 Unit `row[33]` (`mana_collect`) | 技能: `spawn_limit/16`；塔兵: 支援 Unit `row[33]` | Unit: `multiple_targets/5`；Proj: `chained_hit_count/5`；AOE: `0` |
| **39** | 复制主战 Unit `row[34]` (`mana_death`) | 技能: `buff_id>=0`；塔兵: 支援 Unit `row[34]` | Unit: `buff_on_dmg>=0`；Proj: `tgt_buff>=0`；AOE: `buff_id>=0` |
| **40** | 复制主战 Unit `row[35]` (`kamikaze`) | 技能: `aoe_id>=0`；塔兵: 支援 Unit `row[35]` | Unit: `aoe_on_hit>=0 \|\| death_aoe>=0`；Proj: `spawn_aoe>=0`；AOE: **`deflects_proj`** |
| **41** | 复制主战 Unit `row[36]` (`hides`) | 技能: `clamp(max_charges/4, 0, 2)`（修 30/35 单充能！） | Unit: `life_time_ms/60000`；AOE: `life_ms/15000`；Proj: `0` |
| **42** | 复制主战 Unit `row[37]` (`pushback`) | 塔兵: 支援 Unit `row[37]` | Unit: `proj_speed/1200`；Proj: `homing`；AOE: `cloning` |
| **43** | 复制主战 Unit `row[38]` (`multi_tgt`) | 塔兵: 支援 Unit `row[38]` | Unit: `ability_id>=0`；Proj: `drag_back_speed>0`；AOE: `only_own` |
| **44** | 复制主战 Unit `row[39]` (`buff_dmg`) | 塔兵: 支援 Unit `row[39]` | Unit: `symlog10(damage_special_l11)`；Proj/AOE: `0` |
| **45** | 复制主战 Unit `row[40]` (`aoe_hit/death`) | 塔兵: 支援 Unit `row[40]` | Unit: `symlog10(dash_damage_l11)`；Proj/AOE: `0` |
| **46** | **【新增】** `clamp(minimum_range_u / 12000.0, 0, 2)`（**Mortar `3500/12000`, Xbow `0.0`**, Fisherman `3500/12000`） | 塔兵: 支援 Unit `min_range/12000` | Unit: `clamp(minimum_range_u / 12000.0, 0, 2)`（不覆盖 `col 15/16`！）；Proj/AOE: `0` |
| **47** | `clamp(sum(mech_128) / 10.0, 0, 2)` | 全族同 | 全族同 |
| **48..63** | `tanh(mech_128 @ _MECH_PROJ_128_TO_16)`（16 维固定机制哈希投影，固定投影矩阵 SHA 锁死） | 全族同 | 全族同 |

#### (2) 30+ 物理盲区与 `Mirror / MergeMaiden` 强制校验规则
- **100% CRTB 自动图遍历（零单卡名特判）**：覆盖全部 13 项红队补录盲区——① 244 对空 AOE `hits_air`；② 7 张混合/挂载防空（`GoblinGang/Rascals/Goblinstein/GoblinGiant/RamRider/ElectroGiant/GoblinMachine`）；③ 27 张亡语/自爆卡；④ `FirespiritHut` 归位步行单位；⑤ 塔精确半径（公主 `1.0` / 国王 `1.4`）与建筑方块-圆相交 `within_circle_shape`；⑥ 护盾不过穿致死判定；⑦ 武僧反弹盾 `deflects_projectiles`；⑧ 落地带法术单位（`MegaKnight 428 / ElectroWizard 192 / IceWizard 90 / Tesla_EV1 150`）；⑨ 矿工 `83t` / 钻机 `96t` 潜行、9 跳河兵、3 悬浮兵、刺客无敌帧、渔夫钩子 (`7.0/3.5`)；⑩ 飞刀弹匣 (`0..8`)、大厨煎饼、电车 `load_timer_ms`、进化双桶镜像联动；⑪ 己方在途法术去重；⑫ 群体单位圣水权重均摊 `table_unit_elixir_weight`；⑬ `ActionGhost` 量化对拍门槛（见 §7.4）。
- **`MergeMaiden` (`vid=124`) & `Mirror` (`form==3`)**：解码器对 `hand[0..3]` 与 `opp_hand[0..3]` 的 `static_idx` 映射规则为：若 `id == 124`，按 `hf[16] > 0.5 || (!is_mirror && hf[15] < 0.5 && free_elx >= 0.60)` 选择 `230`（6 费空）或 `229`（3 费地）；若 `form == 3`（Mirror），`h[t]` 存实际复制对象 V2 ID，实际 L+1 等级倍率与有效费直接由引擎整数等级表计算后写入 `hf[0, 13, 14, 20..25]` 与 `CARD_DESC_516`（绝不盲目全表乘 `1.10`！）。

---

### 3.3 表 C：全部非实体动态 Token（`global`, `hand`, `queue`, `ability`, `own_pending`, `opp_cycle`, `deck_meta`, `opp_recent`, `aux_xy[30]` 与 Critic 私有槽）精确布局

> 任何未在表中列出的列（截至 col 63）强制填 **`0.0f`**。

1. **Token `0` — `global[64]`（公开全局与对称塔势）**：
   - `0`: `section_left_ms / 180000` · `1`: `rate_mult / 3` · `2`: `overtime` · `3`: `tiebreak` · `4`: `own_elx / 10` · `5`: `free_elx / 10` · `6`: `promised_whole / 10` · `7..9`: `opp_elx_[lo, est, hi] / 10`（公开因果区间） · `10`: `(opp_hi - opp_lo) / 10` · `11`: `(own_elx - opp_est) / 10` · `12`: `own_crowns / 3` · `13`: `opp_crowns / 3` · `14`: `own_king_awake` · `15`: `opp_king_awake`
   - `16..21`: 当前塔相对 HP（`16/17` 经 `min/max` 清洗己公主、`18` 己王、`19/20` `min/max` 敌公主、`21` 敌王）
   - `22..27`: 当前塔绝对 HP `/ 5000`（`22/23`, `25/26` `min/max` 清洗）
   - `28..33`: `t+20` 塔损 `/ 2000`（`28/29`, `31/32` `min/max`）
   - `34..39`: `t+min(60, H)` 塔损 `/ 2000`（`34/35`, `37/38` `min/max`）
   - `40..45`（严格左右对称决胜与倒计时信号，不再放无用 `t+120` 塔损！）：`40`=`clamp((min_alive_own_hp - min_alive_opp_hp)/1000, -3, 3)` · `41`=`clamp((300000 - clock_ms)/300000, 0, 1)` · `42`=`clamp((rate_len_ms - rate_elap_ms)/60000, 0, 2)` · `43`=`own_king_inflight_dmg/1000` · `44`=`opp_king_inflight_dmg/1000` · `45`=`own_production_stop_ms/2000`
   - `46..49`: 公主塔首击 ETA（`46/47` 己 `min/max`, `48/49` 敌 `min/max`） · `50..53`: 在途法术伤 `/1000`（`50/51` 己 `min/max`, `52/53` 敌 `min/max`） · `54`: `tick / 6000` · `55`: `own_is_modern`（仅本席！） · `56`: `own_has_played` · `57`: `opp_has_played_public` · `58/59`: `own/opp_collectors * 0.25` · `60/61`: `own/opp_troop_cnt / 20` · `62/63`: `own/opp_total_hp / 10000`。
2. **Token `1..4`（公开 `hand4`）& Token `88..91`（特权 `opp_hand4`）**：
   - `0..19`: 严格沿用 `sim_capi_v2.cpp:2298-2318 / 3185-3211`（`0`=eff_cost/10, `1`=affordable, `2`=is_pend, `3`=legal_cnt/576, `4`=deficit/10, `5`=is_even, `6`=deploy_any, `7`=1, `8`=is_evo_slot, `9`=is_evo_ready, `10`=evo_count/cycles, `11`=evo_rem*0.5, `12`=is_hero_slot, `13`=is_mirror_valid, `14`=actual_mirror_mult, `15`=is_merge_maiden, `16`=mm_high, `17`=mm_elx_delta, `18`=is_champ, `19`=slot_legal）
   - `20`: `form / 4.0` · `21`: `actual_card_level / 16.0` · `22`: `base_v2_id / 256.0` · `23`: `resolved_payload_valid` · `24`: `mirror_evo_known` · `25`: `public_known_evo_progress` · `26..63`: `0.0`。
3. **Token `5..8`（公开 `queue4`，尾 3 牌规范化）& Token `92..95`（特权 `opp_queue4`，真序）**：
   - `0..11`: 严格沿用 `sim_capi_v2.cpp:2344-2356 / 3236-3248`（公开 `queue[1..3]` 强制清 `0, 2, 3`） · `12`: `form / 4.0` · `13`: `actual_level / 16.0` · `14..63`: `0.0`。
4. **Token `9..10`（公开 `ability2`）**：
   - `0..23`: 沿用 `sim_capi_v2.cpp:2417-2465`（**`af[7]` 清洗为 `pos_ok ? |x-0.5|*2 : 0.0`**，精确坐标写 `w[336..337]`） · `24`: `src_v2_id / 256.0` · `25`: `charges_known` · `26`: `cur_charges / max_charges` · `27`: `single_deploy_exhausted` · `28..63`: `0.0`。
5. **Token `11..14`（公开 `own_pending4`）& Token `96..99`（特权 `opp_pending4`）**：
   - `0..11`: 沿用 `sim_capi_v2.cpp:2555-2566`（**`pf[1]` 清洗为 `pos_ok ? |x-0.5|*2 : 0.0`**，精确坐标分别写 `w[338..341]` 与特权 `w[368..371]`） · `12`: `form / 4.0` · `13`: `order_idx / 4.0` · `14`: `tracked_cost_valid` · `15..63`: `0.0`。
6. **Token `15..22`（公开 `opp_cycle8`）**：
   - `0..15`: 沿用 `sim_capi_v2.cpp:2599-2617`（**`f[5]` 清洗为 `pos_ok ? |x-0.5|*2 : 0.0`**，精确坐标写 `w[342..349]`；`f[15]` 仅对有循环冷却技能非零，单充能不伪造 1s CD！） · `16`: `form / 4.0` · `17`: `ability_state_known` · `18`: `public_deploy_ability_exhausted` · `19`: `visible_rem_charges_frac` · `20`: `visible_casts_this_deploy / 4.0` · `21`: `public_draw_holes / 8.0` · `22..63`: `0.0`。
7. **Token `23` — `deck_meta[64]`（严格公开白名单，禁止任何对手私有/路由/先验信息！）**：
   - `0/1`: `own/opp_public_tower_troop_id / 256.0` · `2..9`: 按 ID 升序排列的己方 8 张基础卡 `/ 256.0` · `10..17`: 同序己方 `slot_flags / 2.0` · `18`: 己方平均基础费 `/ 10.0` · `19`: 对手已见不同基卡数 `/ 8.0` · `20/21`: 己方/公开敌方累计出牌数 `/ 128.0` · `22/23`: 己方/公开敌方可见已花费圣水 `/ 256.0` · `24/25`: 己方/敌方累计已损塔血 `/ 20000.0` · `26..31`: 双方落选 `[own_char, own_proj, own_aoe, opp_char, opp_proj, opp_aoe] / 128.0` · `32/33`: `true_own_pending_count / 8.0`, `pending_overflow_flag` · `34..38`: `H / 120.0`, `phys_ghost_valid`, `ability_ghost_enabled`, `idle_mode / 2.0`, `public_ghost_fault` · `39..63`: `0.0`。
8. **Token `24..39`（公开 `opp_recent[16]`）**：
   - `0..7`: 沿用 `sim_capi_v2.cpp:2636-2643`（**`rf[1]` 清洗为 `pos_ok ? |x-0.5|*2 : 0.0`**，精确坐标写 `w[350..365]`） · `8`: `form / 4.0` · `9`: `is_ability_event` · `10`: `rank / 16.0`（保留相对时序，不依赖饱和 age！） · `11`: `pos_valid` · `12..63`: `0.0`。
9. **Token `100` — `priv_global[64]`（仅 Critic，Critic 局部索引 `76`）& `101..103`（全 `0`）**：
   - `0..23`: 沿用 `sim_capi_v2.cpp:3129-3157`（`8..19` 4 对公主塔经 `min/max` 清洗，`22` 经 `|x-0.5|*2` 清洗）
   - `24..28`: 线包恒 `0.0`；**Critic 解包后反对称注入 `[±z_eff, ±v_eff, 1 - v_eff², ±b_t, s_t]`**！
   - `29`: `god_ghost_ran ? 1.0 : 0.0` · `30..63`: `0.0`。
10. **`aux_xy[30]`（公开 `w[336..365]`）+ 特权 `opp_pending_xy[4]`（`w[368..371]`）精确槽位映射**：
    - `aux_xy[0..1]` (`w[336..337]`) → `dec[9..10]` (`ability[0..1]`)
    - `aux_xy[2..5]` (`w[338..341]`) → `dec[11..14]` (`own_pending[0..3]`)
    - `aux_xy[6..13]` (`w[342..349]`) → `dec[15..22]` (`opp_cycle[0..7]`)
    - `aux_xy[14..29]` (`w[350..365]`) → `rec[0..15]` (`opp_recent[0..15]`)
    - `priv_xy[0..3]` (`w[368..371]`) → Critic 局部槽 `72..75` (`opp_pending[0..3]`)。

---

## 4. C++ 8 类机制 `EffectOracle` + `H2-Card` 线格式与 C ABI

### 4.1 `CARD_DESC_516[516, 24]` 物理描述符与 8 类机制处理器精确公式

`CARD_DESC_516` 行 `0..255` 对应基础/Evo/Hero，`256/257` 对应 `MergeMaiden low/high`，`258..515` 对应各卡的 Mirror（精确 L+1 整数表缩放，而非盲目全表 `×1.10`）：
`[0:is_spell, 1:is_bldg, 2:is_air, 3:atk_air, 4:tgt_bldg_only, 5:sp_rad_tiles, 6:sp_dmg_k, 7:sp_ct_k, 8:sp_bldg_k, 9:sp_spd_tiles_per_tick, 10:sp_first_hit_delay_ticks, 11:is_roll, 12:roll_len, 13:roll_hw, 14:is_top3, 15:is_void, 16:pull_tiles, 17:is_ally_buff, 18:is_summon, 19:atk_range_tiles, 20:min_range_tiles, 21:sight_range_tiles, 22:deploy_aoe_dmg_k, 23:can_deploy_anywhere]`。

所有格心在自视角以棋盘中轴 `9.0` 为原点：奇宽 `gx = c + 0.5 - 9.0, gy = r + 0.5`；偶宽 `gx = c - 9.0, gy = r`（`c=0` 或 `r=0` 强制非法清零）。所有计算仅遍历**公开存活、非地下/无敌（`ef[22] == 0`）的全量实体**，先算整数 HP 与护盾（**护盾不过穿**：`shield > 0` 时单次伤害不可直接致死，先扣盾），并扣除己方 `own_pending` 在途法术已覆盖伤害防止重复过杀：

1. **圆形 / 弹道法术**：`launch = hypot(gx, max(gy - 3.0, 0))`；若 `!is_roll && sp_spd > 0.01`，`flight = launch / sp_spd`（**严格系数 `1.0`**, 禁止 `0.6`！），`t_arr = clamp(20 + sp_dly + flight, 20, 120)`；插值权 `w26 = clamp((t_arr - 20)/40, 0, 1)`，选存活位 `t_arr >= 45 ? ok60 : ok20`（`H=80` 可扩展三段 `20-60-80`），在 `(xe, ye)` 处做建筑方块-圆 `within_circle_shape` / 兵种 `d² < (sp_rad + col_r)²`。
2. **滚动法术（`Log 10.1×1.95`, `BarbLog 4.5×1.30`, `BarbLog_hero`, `Snowball_EV1`）**：垂直部署点起步，矩形扫掠 `|xe - gx| < roll_hw + col_r && gy - col_r <= ye <= gy + roll_len + col_r`，路径到达时刻 `t(ye) = 20 + drop_dly + max(0, ye - gy) / roll_spd`；`BarbLog` 末端召唤野蛮人计入 `ch9` 不混入直接塔伤；`Snowball_EV1` 叠加前推 `4.0` 格。
3. **雷电 / 藤蔓（`is_top3 == 1`）**：按引擎逐轮重选规则（每跳选当前 `hp + shield` 严格最大、平局沿 live 序、剔除已击集合，最多 3 目标），绝不一次性把所有同血目标全部入选；藤蔓叠加对空击落。
4. **虚空（`is_void == 1`）**：按有效命中数 `n` 分 3 档查 L11 整数表（**塔与兵使用各自独立比例！**）：`n<=1`: `(v_u=1.0, v_t=1.0)`（`2088 / 291`）；`2<=n<=4`: `(1005/2088, 153/291)`；`n>=5`: `(504/2088, 105/291)`。
5. **地震与持续伤**：`dmg = en.is_tw ? sp_ct*v_t : (en.is_bldg ? sp_bldg*v_u : sp_dmg*v_u)`（地震 `sp_dmg=0.243`, `sp_bldg=0.850` [3.5×], `sp_ct=0.144`），严禁对塔再乘建筑倍率；毒药/地震按窗口停留折算。
6. **飓风（`pull_tiles > 0.1`）**：对非建筑可动目标算拉扯终点 `(pax, pay)`；仅当 `own_king_asleep && hypot(pax, pay - 3.0) <= 3.8` 计入 `ch6`（拉醒己王）；`ch7` 计入 `max(0, d_own_P_after - d_own_P_before) * elx * 0.05`（远离己塔 Δ威胁正收益）。
7. **召唤、复制与友军增益**：`is_buff`（克隆/狂暴/治疗）仅累加范围己方非塔单位 `elx / 10` 入 `ch8`，**严禁置 `wakes_king=1`**；`is_summon`（墓园/飞桶/进化双桶/速递/滚筒）将围塔/后排召唤威胁计入 `ch9`（进化飞桶同步叠加镜像列 `18 - c` 威胁），绝不伪造保证直伤 `ch2`。
8. **单位、建筑、攻城与拉扯**：普通单位 `t_arr=20+deploy`，钻地矿工/钻机按 `20 + launch/spfs + deploy`；`ch0..2` 视线拉扯（含 `EXTRA_SIGHT_TO_CROWN_TOWERS = 2.0` 与建筑/空军兼容过滤）；`ch6..7` 精确射程判定 `d² <= (atk_r + col_self + target_r)² && (min_r < 0.5 || d² >= (min_r + col_self + target_r)²)`（**Mortar `min_r=3.5` 严格扣内圈盲区，Xbow `min_r=0.0` 不扣！**）；`ch8` 落地附带法术（超骑/电法/冰法/进化电塔）。

### 4.2 16 通道精确定义、量化编码与 `alpha_phys[2, 16]` / `Wcf[2, 16, 32]`

| Ch | 法术行 (`family=1`, `is_spell=1`) | `α_spell` | 单位/建筑行 (`family=0`, `is_spell=0`) | `α_unit` |
|---:|---|---:|---|---:|
| **0** | 非塔非建筑敌兵有效伤 (`/1000`, `<=3.9`) | **`+4.5`** | 可拉扯敌兵数 (`×0.2`, 排除塔/建筑/地下) | **`+0.5`** |
| **1** | 斩杀敌圣水价值 (`×0.1`, 整数判死+护盾不穿透) | **`+4.5`** | 可拉扯敌圣水 (`×0.1`, 锁建筑兵 `1.5×`) | **`+1.0`** |
| **2** | 敌塔有效伤 (`×2/1000`, `<=3.9`) | **`+4.0`** | 跨中线双塔风筝拉扯 (`gx*xe < -0.25 && gy<=16`, `×0.25`) | **`+0.5`** |
| **3** | 误开沉睡敌国王塔 (`0/1`, 仅 `sp_ct>0\|\|summon`) | **`-3.0`** | 己方活跃防御塔交叉火力覆盖 (`0.5/塔`, `<=3.9`) | **`+1.5`** |
| **4** | 命中空军敌圣水 (`×0.1`) | **`+0.5`** | 敌方溅射风险（用修复后 `eff_splash_rad`, `0.5/源`） | **`-2.0`** |
| **5** | 命中总敌圣水 (`×0.1`, 打断充能/递增加权 `2.5×`) | **`+1.0`** | 距最近建筑距离 (`min_d / 32.0`) | **`0.0`** |
| **6** | 飓风拉醒己方沉睡国王塔圣水 (`×0.1`) | **`+3.0`** | 落点直锁敌塔 (`0/1`, Mortar 扣 3.5 内圈, Xbow 0) | **`+2.5`** |
| **7** | 飓风拉离己公主塔 Δ威胁收益 (`×0.05`) | **`+1.0`** | 射程内可攻击敌圣水 (`×0.1`, 尊重对空与 `min_r`) | **`+1.0`** |
| **8** | 己方克隆/狂暴/治疗受益圣水 (`×0.1`) | **`+2.0`** | 单位落地附带法术有效伤 (`/1000`: 超骑/电法/冰法/进电塔) | **`+2.0`** |
| **9** | 召唤法术围塔/后排威胁分 (`<=3.9`, 含进双桶镜像) | **`+1.5`** | 防法术同砸安全区 (`min_dist_own_tower > 5.5` 格, `0/1`) | **`+0.5`** |
| **10** | 非塔敌建筑有效伤 (`/1000`, 地震 `3.5×`) | **`+2.5`** | 过河标志 (`gy > 16.0 ? 1 : 0`) | **`0.0`** |
| **11** | 己方待落/场上友方 AOE 重叠惩罚 (`0..3.9`) | **`-1.5`** | 敌方在途投射物/AOE 危险度 (`0..3.9`) | **`-2.5`** |
| **12** | 归一化到达时间 `t_arr / 90.0` | **`0.0`** | 己方同路坦克掩护度 (`1.5..4.5` 格友军 `0.25/个`) | **`+0.5`** |
| **13** | 敌武僧反弹盾告警 (`0/1`, 仅投射物法术) | **`-3.0`** | 敌公开手牌/循环已知反制法术风险 (`0..1`) | **`-0.5`** |
| **14** | `can_deploy_anywhere ? 1 : (gy > 16 ? 1 : 0)` | **`0.0`** | 偶宽建筑标识 (`is_even ? 1 : 0`) | **`0.0`** |
| **15** | 精确合法落点掩码 (`0/1`) | **`0.0`** | 精确合法落点掩码 (`0/1`) | **`0.0`** |

- **安全 `int8` ↔ `uint32` 打包与解包**：
  - C++ 写：`q = clamp(lround(v * 32.0f), -127, 127)`；`w |= uint32_t(uint8_t(int8_t(q))) << (8 * k)`（严禁有符号负数直接左移！）。
  - JAX 读：`raw = ((u32[..., None] >> [0,8,16,24]) & 255).astype(int32)`；`cf = ((raw ^ 128) - 128).astype(float32) * (1.0 / 32.0)`，乘 `mask[..., None]`。
- **Fused Gated Split-Family Tile Projection（零跨族串扰 + 2× MXU K-维利用）**：
  ```python
  sp_f = hand_is_spell[:, :, None, None].astype(jnp.float32)           # [B, 4, 1, 1]
  cf_gated = jnp.concatenate([cf * (1.0 - sp_f), cf * sp_f], axis=-1)  # [B, 4, 576, 32]
  cf_proj = linear(cf_gated, w_cf.reshape(32, c_tile), use_bf16=bf)    # w_cf: [2, 16, c_tile]
  phys_bias = linear(cf_gated, alpha_phys.reshape(32, 1), use_bf16=bf)[..., 0]
  ```
  同理 `opt_cf_proj` 为 `[2, 32, d_plan]`，对 `[cf_exp, cf_max]` 做同样的门控拼接投影。

### 4.3 `H2-Card` 无损分桶线格式与片上还原契约

- **线格式（`mode = 3`）**：每芯 `c ∈ {0..3}` 按逻辑席 `r ∈ [0, 2E)`、手牌 `h ∈ [0, 3]` 扫描，凡 `hand_valid[r, h] && legal_action_mask[r, 1+h]` 为真，将该牌完整稠密 `[576, 4] uint32`（`9,216 B`）连续写入 `dst_oracle[c, pos++, :, :]`；非法牌直接跳过（**0 写、0 传**）。
- **固定桶档位（防止动态重编译、永不丢牌）**：记 `full_cards = 2 * E * 4`（TPU `1024`，CPU-4 `16`），`card_caps = sorted({max(1, full_cards // d) for d in (16, 8, 4, 2, 1)})`（TPU 即 `{64, 128, 256, 512, 1024}`）。取四芯最大合法牌数 `max_chip_cards`，向上选最小 `cap >= max_chip_cards`；溢出 `> full_cards/2` 自动落入 `full_cards`（100% 无损稠密）。
- **片上还原 `unpack_h2_card_onchip(u, compact_cards)`（0 popcount, 576× 更少 gather）**：
  ```python
  card_elig = (((u[:, 1:5] & 65536) > 0) & (((u[:, 176:177] >> jnp.arange(4, dtype=jnp.uint32)) & 1) > 0)).reshape(-1)
  ranks = jnp.cumsum(card_elig.astype(jnp.int32)) - 1
  safe_idx = jnp.where(card_elig, jnp.minimum(ranks, cap - 1), cap)
  padded = jnp.concatenate([compact_cards, jnp.zeros((1, 576, 4), dtype=jnp.uint32)], axis=0)
  dense_u32 = padded[safe_idx].reshape(n, 4, 576, 4)  # 校验：与 H1 逐比特 np.array_equal!
  ```
- **强制校验钩子**：`H1` 稠密（`mode=1`）始终作为黄金参考与单席部署格式保留；每次训练启动与单测必须执行 `H1 == unpack_h2_card_onchip(H2-Card)` 逐比特 `0-diff` 断言。

### 4.4 `even_pool_2d(H_odd)` 精确公式（训练后偶宽等变性保障）

```python
def even_pool_2d(g: jax.Array) -> jax.Array:  # g: [B, 32, 18, C]
    horiz = 0.5 * (g[:, :, :-1, :] + g[:, :, 1:, :])              # [B, 32, 17, C]
    mid   = 0.5 * (horiz[:, :-1, :, :] + horiz[:, 1:, :, :])      # [B, 31, 17, C]
    valid = jnp.concatenate([horiz[:, :1, :, :], mid], axis=1)    # [B, 32, 17, C]
    return jnp.concatenate([jnp.zeros_like(g[:, :, :1, :]), valid], axis=2)  # col0 == 0.0!

home_odd  = jnp.concatenate([home_half, home_half[:, ::-1]], axis=1)         # [32, 18]
home_even = even_pool_2d(home_odd[None, ..., None])[0, ..., 0]               # [32, 18]
```
所有合法偶宽格均满足 `r >= 1, c >= 1`，其值为精确 4 点对称均值，故在 1,000 步非零 AdamW 更新后依然满足 `tile_even_max_abs <= 1e-5`（FP32）且 `even_col0_max_prob == 0.0`！

### 4.5 完整 `extern "C"` V4 扩展 ABI 原型（增补进 `../engine/include/crsim/sim_capi_v2.h`）

```c
#define CRSIM_V4_SCHEMA_MAJOR       4
#define CRSIM_V4_SCHEMA_MINOR       1
#define CRSIM_V4_STRIDE_U32         3712
#define CRSIM_V4_ORACLE_U32_SEAT    9216
#define CRSIM_V4_ORACLE_U32_CARD    2304
#define CRSIM_V4_STATIC_ROWS        2048
#define CRSIM_V4_STATIC_COLS        64
#define CRSIM_V4_CARD_DESC_ROWS     516
#define CRSIM_V4_CARD_DESC_COLS     24

// layout: 0=[2,N] physical, 1=[C,2,E] physical, 2=[C,2,E] ROLE_CHIP logical
// oracle_mode: 0=none, 1=H1 dense [rows,4,576,4] u32, 3=H2-Card [C,cap_cards,576,4] u32
// flags: bit0=include_privileged, bit1=enable_oracle, bit2=single_seat_public, bit3=single_seat_red
typedef struct CrSimV4Out {
    uint32_t struct_size, schema_major, schema_minor, layout;
    uint32_t n_env, n_chip, flags, oracle_mode;
    const uint8_t* first_side;      // layout==2 时必需, N entries in {0,1}
    uint64_t first_side_count;
    uint32_t* packed_u32;           // 64B 对齐; 容量 >= rows * 3712
    uint64_t packed_words;
    uint32_t* oracle_u32;           // 64B 对齐; mode=1 >= rows*9216, mode=3 >= C*full_cards*2304
    uint64_t oracle_words;
    int32_t* out_chip_counts;       // [C] 每芯实际合法牌数 (mode=3)
    int32_t* out_bucket_cap;        // [1] 选中桶容量 cap_cards (mode=3)
    int64_t* out_stats;             // [8]: nz, sat, elig_tiles, elig_cards, sentinel_w0, bucket_cap, overflow_ent, reserved
    uint8_t* accepted;              // [N, 2] physical blue/red
    uint64_t accepted_bytes;
    uint8_t* fault;                 // [N] bit0=step_exc, bit1=public_ghost_fault, bit2=oracle_fault
    uint64_t fault_bytes;
    float* prev_towers_hp;          // [N, 6] FP32 物理蓝视角步前 6 塔血量 (用于 eff_v2 PBRS)
    float* curr_towers_hp;          // [N, 6] FP32 物理蓝视角步后(重置前) 6 塔血量
    uint64_t towers_hp_floats;      // >= 6 * N
    int32_t sentinel_env, sentinel_card, sentinel_tile, sentinel_q0; // <0 禁用哨兵
} CrSimV4Out;

CRSIM_V2_API int32_t crsim_v2_query_obs_v4(
    uint32_t* out_major, uint32_t* out_minor, uint32_t* out_stride_words, uint8_t out_schema_sha256[32]);

CRSIM_V2_API int32_t crsim_v2_static_tables_v4(
    const CrSimV2Tables* tables, float* dst_2048x64, uint64_t count, uint8_t out_static_sha256[32]);

CRSIM_V2_API int32_t crsim_v2_card_desc_v4(
    const CrSimV2Tables* tables, float* dst_516x24, uint64_t count, uint8_t out_desc_sha256[32]);

// 仅提取当前状态 (不推进、不消费种子); 含 H1 / H2-Card 两种 oracle_mode
CRSIM_V2_API int32_t crsim_v2_vecenv_pack_v4(CrSimV2VecEnv* vec, const CrSimV4Out* out);

// 融合步进 + 公开快照 + pack_v4 + EffectOracle (H1 或 H2-Card) 于同一 OpenMP 线程池内完成，杜绝二次 Ghost!
CRSIM_V2_API int32_t crsim_v2_vecenv_step_v4(
    CrSimV2VecEnv* vec,
    const int32_t* blue_slot, const int32_t* blue_tile,
    const int32_t* red_slot,  const int32_t* red_tile,
    const CrSimV2StepMetaBuffers* meta,
    const CrSimV4Out* out);

// 独立 H2-Card 诊断/单测入口（固定同一批观测比较 H1 vs H2-Card 0-diff）
CRSIM_V2_API int32_t crsim_v2_vecenv_oracle_h2c(CrSimV2VecEnv* vec, const CrSimV4Out* out);

// 单局单席纯公开部署提取（强制 flags.bit2=1, bit0=0, layout=0, mode=1 H1; 零特权字节！）
CRSIM_V2_API int32_t crsim_v2_battle_extract_obs_v4_public(
    const CrSimV2Battle* battle, int32_t observer_side, int32_t ghost_horizon, int32_t ghost_idle_mode,
    uint32_t* out_packed_3712, uint32_t* out_oracle_9216, uint8_t* out_fault);
```
- **严格校验与错误码**：调用前验证 `struct_size`, 版本号, 指针非空且互不别名, `packed_u32 / oracle_u32` 64B 对齐, 64 位无溢出容量, 句柄空闲。`meta` 允许为 `NULL`（精简 v4 调用），若 `meta` 与 `out->prev/curr_towers_hp` 同时非空则写入完全一致的步前/重置前 6 塔血量。返回：`0` 成功，`-1` 参数/版本错，`-2` 异步忙，`-3` 容量/对齐/别名错，`-4` 非法状态。单行模拟异常通过 `fault[i]` 与 `accepted[i]` 报告，不得中断全批。

---

## 5. `Apex-18M-E3P2`、`Crit-Z2-DualLane-Fast`、`ROLE_CHIP` 与三层隐私契约

### 5.1 核心模型前向与 `FastZ2DualBandBroadcast` 规范
- **`FastZ2DualBandBroadcast`（位于每次空间交换卷积之后，0 致盲、0 MXU 填充）**：
  - 将 `h = z2_rms(b_hw, lb_n_half)` (`[B, 16, 9, 256]`) 沿高度分为 4 条保方差纵带 `bands = sum(h.reshape(B, 4, 4, 9, 256), axis=2) * 0.5`；
  - 构造严格 Z2 对侧翻转 `bands_flip = concat([bands[:, :, ::-1, 128:], bands[:, :, ::-1, :128]], axis=-1)`；
  - 经 `z2_linear(lb_own_half)` 与 `z2_linear(lb_opp_half)` 后，按 `lb_v4_same[4,4]`、`lb_v4_opp[4,4]` 混合 4 带并广播回 `[B, 16, 9, 256]`；
  - 叠加 0-ULP 对称横向均值 `row_m` 经 `z2_linear(lb_row_half)`，残差缩放 `0.5`。
- **`Crit-Z2-DualLane-Fast`（`6,956,800` 参数，2L × 2ep）**：
  - 80 槽索引 `c_idx = [0..14, 23, 40..87, 88..103]`，局部槽 `76` = `priv_global`，注入 `[±z_eff, ±v_eff, 1-v_eff², ±b_t, s_t]` 至列 `24..28`；
  - 4 象限软权重 `w_l = σ(-0.8 x_c) * m`, `w_r = σ(+0.8 x_c) * m`, `v_own = σ(0.5(16 - y))`, `v_opp = σ(0.5(y - 16))`；`Q_norm = Q_all / (sum(Q_all, -1, keepdims=True) + 1.0)`；
  - 输入端 1 次 O(N) 注入（空间槽取同/对侧路上下文，非空间槽取 `[0.5(L+R), |L-R|]`）→ 2L Transformer (`d=256, 2×128, ff=768`) → 读出 `[x[:,0], pooled, 0.5(g_ol+g_or), |g_ol-g_or|, 0.5(g_pl+g_pr), |g_pl-g_pr|]` → 3 块 `w=768` BroNet → 105 维双向反对称平均；
  - **可切换配置**：同文件保留 `crit_mode ∈ {"duallane", "pair12"}` 及 `crit_layers ∈ {2, 3}`、`crit_epochs ∈ {1, 2}`。

### 5.2 Type-II 哈达玛 `ROLE_CHIP` 零拷贝席位映射契约

```text
设每芯局数 E=128 (偶数), Q = E/2 = 64, L = E + Q = 192
局号 j = i % E, 芯号 c = i // E, 物理席 s ∈ {0=Blue, 1=Red}
  j < Q  (SP)  : first_side[i] = p[j] = 0        (奇偶局配对: (A,B,swap=0) / (B,A,swap=1))
  j >= Q (非SP): first_side[i] = p[j] = (j-Q)&1  (奇偶局配对: 两局物理均为 (A,B,swap=0))

逻辑席映射 (自逆变换!):
  a = s XOR p[j]                # a=0: 逻辑第一席(必为学习席); a=1: 逻辑第二席(SP学/非SP冻)
  r = a * E + j                 # 芯内行号 0..255; is_learner = (r < L) 精确成立!
  dst_row = (c * 2 + a) * E + j # C++ 直接零拷贝写入 packed_u32 & oracle_u32!
```
- **片上反散射回传（仅 `4 KB / tick`）**：TPU `rollout_step` 将逻辑动作 `act[2, E, 3]` 还原为物理蓝/红动作 `blue_a = where(p, act[1], act[0])`, `red_a = where(p, act[0], act[1])`，转成 `slot = gate * (opt + 1)`, `tile = where((slot>0)&(slot<5), tile, 0)`，仅回传 `[4, 2, E, 2] int32`（`4,096 B`）给宿主调用 `step_v4`！
- **Critic & 赛果符号一致**：定义 `sign = 1 - 2 * p[j]`；Critic `reshape(2, E, ...).swapaxes(0, 1)` 以 `a=0` 为正方，所有标量统一乘 `sign`：`R0 = sign * winner_blue`, `z0 = sign * z_blue`, `Φ0 = sign * Φ_blue`（若 `z` 已按逻辑牌序查表则不再乘）；学习席优势 `adv_L = concat([adv0[:E], -adv0[:Q]])`。
- **异常与异步成对**：`fault[i] != 0` 时禁止计为和棋，断开该局 GAE 递推并隔离该 `pair_id`；复用逐行 `active/next/deque` FIFO 预置下一局，完赛双局按全局 `pair_id` 异步归档，绝不阻塞 PPO。

### 5.3 三层负向隐私隔离契约（开工与每次 CI 必过！）

1. **Layer 1（引擎级隐状态扰动测试）**：调用 `crsim_v2_battle_debug_perturb_private_state` 随机扰动敌方手牌、圣水、RNG、隐形待执行指令及开启/关闭 GodGhost，重新调用 `pack_v4` 与 `EffectOracle` → 己方公开 `packed_u32[0..87, 104..365, 384..3199]` 与 `oracle_u32` **必须逐比特 `0-diff`**！
2. **Layer 2（特权槽随机投毒测试）**：向同一实包 `packed_u32` 的全部特权区 `[88:104]`、`[368:384]`、`[3200:3712]` 注入随机非零噪声，分别跑 `actor_forward(decode_actor_public(...))` 与 `critic_forward(decode_critic_pair(...))` → **Actor 全部 logits（gate/opt/tile）与全部辅助输出（`aux_val / aux_bel / aux_sp`）必须逐位 `np.array_equal`（`0.0` 差）**，且 **Critic 输出必须显著响应（`!= 0`）**！
3. **Layer 3（训练解码 vs 纯部署 `act_obs_v4_public` 逐层等价性测试）**：将同一公开单席包分别送入训练期 `decode_actor_public → actor_forward` 与导出 `.npz` 的 `早期公开适配器` → 全三头 logits 最大差 `<= 1e-6`（FP32），且导出器 `assert_pure_actor_only` 强制 `critic_param_count == aux_param_count == 0`。

---

## 6. 算法精确数学公式与全量冻结超参表

### 6.1 截断安全 B4-Free 残差价值 + `eff_v2` PBRS + 含和 WDL + `TerminalReplay`

1. **因果先验与离线终局标签严格隔离**：
   - **在线因果字段（唯一允许入 Critic 前向）**：`decision_index: u32`（每局从 0 递增，重置归 0），`expected_rem_steps = max(0, 1024 - decision_index)`，开局冻结 `prior_version` 与 `z_eff = 2 * atanh(clip(w_conf * tanh(z_raw / 2), -1+1e-5, 1-1e-5))`，因果基线 `b_t = (0.9998 ** expected_rem_steps) * tanh(0.5 * z_eff)`，动态防削顶尺度 **`s_t = 1.0 + |b_t|`**。
   - **估值还原**：`V_t = clip(b_t + s_t * Σ_i softmax(hl_long)_i * c_i, -1.0, 1.0)`，其中 51 桶中心 `c_i = -1.5 + 0.06 * i`（`i=0..50`），目标分布 `hl_targets(y) = softmax(-0.5 * ((c_i - y) / 0.045)^2)`。
   - **离线回放字段（严禁入 Actor/Critic！）**：`replay_steps_to_terminal: int16`（`-1` 表示未知/异常，须先屏蔽！完赛局末步为 `0`，倒数第二步为 `1`），`G_replay = (0.9998 ** ΔT) * winner_r0`，统一残差坐标 **`y_res = clip((G - b_t) / s_t, -1.5, 1.5)`**（由于 `G ∈ [-1, 1]` 且 `s_t = 1 + |b_t|`，数学上恒有 `(G - b_t)/s_t ∈ [-1, 1]`，90/10 爆冷精确落 `-1.0`，永不削顶！）。
2. **严格皇冠序 `eff_v2` PBRS（FP64 计算，彻底消除掉塔正奖励 Bug）**：
   $$\text{eff}_{v2}(a, b, k) = 1500\cdot(\mathbb{1}_{a>0.5} + \mathbb{1}_{b>0.5}) + \min(a, b) + 0.35\max(a, b) + 0.25\,k$$
   $$\Phi(s) = \tanh\!\left(\frac{\text{eff}_{v2}(\text{own}) - \text{eff}_{v2}(\text{opp})}{2500.0}\right), \qquad \text{pbrs}_t = \big(\mathbb{1}_{\neg \text{done}_t}\cdot 0.9998\,\Phi(s'_{t}) - \Phi(s_t)\big) \cdot \text{sign}$$
   - **数学单调性必测 4 项（零破塔正奖证明）**：任意单塔扣血或破塔时 `eff_v2` 严格单调下降——例：己方 `(100, 3000, 4000)` 被破残塔成 `(0, 3000, 4000)` 时 `eff_v2` 骤降 `-1,600`（严禁正跳变）；`1-0` 残局己 `(100, 500, 4000)` vs 敌 `(0, 3000, 4000)` 差值为 `+725 > 0`（旧公式错误给 `-525`）。
3. **双环境组交错 GAE 递推（`n = i + 2`，同环境组下一拍）**：
   - `r_long_t = done_t * winner_r0_t`（故障局 `fault_t=1` 屏蔽并断开递推！）
   - `δ_t = r_long_t + 0.9998 * (1 - done_t) * V_{t+2} - V_t`；策略 TD：`δ_pol = δ_t + pbrs_coef * pbrs_t`
   - `adv_long = GAE(δ_pol, γ=0.9998, λ=0.975)`；价值目标 `G_online = clip(V_t + GAE(δ_t, γ=0.9998, λ=0.99), -1, 1)`
   - 短视野头（`γ_s = 0.985, λ_v = 0.99`）：`r_short = (0.65 * clip(Δ(hp_own - hp_opp)/1500, -1, 1) + 0.25 * Δ(crown_own - crown_opp) + 0.008 * (wasted_opp - wasted_own)) * sign`。
4. **含和 WDL 先验**：
   ```python
   p = clip(0.5 * (1.0 + v_eff), 1e-4, 1 - 1e-4)
   d = clip(draw_rate, 1e-4, 2.0 * min(p, 1.0 - p) * 0.95)
   wdl_prior_logits = log(normalize([max(1e-5, 1 - p - 0.5*d), d, max(1e-5, p - 0.5*d)]))
   ```
   Critic 损失：`L_crit = L_long_hl + 0.4 * L_short_hl + 0.3 * L_wdl`（`L_wdl` 仅对 `done & !fault` 有效完赛局计权，并按 20% 比例混入 `TerminalReplay` 样本）。

### 6.2 解耦三头 PPO + 防黑洞势垒 + 熵控制器 + 2 阶段 PPG 精确损失

1. **解耦三头 PPO 损失（跨 4 芯 `psum` 统一全局分母）**：
   - 条件掩码：`valid = accepted & !fault & is_learner`，`free = valid & can_act`，`play = free & (act_gate == 1)`，`card = play & (act_opt < 4)`；强制等待帧（`!can_act`）不进 `free`，内部全非法分支采用安全 dummy 防止 softmax 均匀污染；
   - 分头比率：`ratio_i = exp(clip(logp_i - old_logp_i, -15, 15))`，`pg_i = -min(ratio_i * adv, clip(ratio_i, 0.8, 1.2) * adv)`，按全局 `N_free / N_play / N_card` 分别求和归一后相加 `pg_tot = pg_gate + pg_opt + pg_tile`；
   - 分头早停 KL 上限：`KL_LIMITS = (0.020, 0.050, 0.090)`，超限触发前缀早停回滚；
   - 归一化熵 `H_frac_i = -Σ_{legal} p_i log p_i / log(max(n_legal, 2))`（仅 `mask_i & (n_legal >= 2)` 纳入），按全芯有效样本数更新双控器：
     `ent_coef_i ← clip(ent_coef_i * exp(clip(0.25 * (TARGET_ENTROPY_i - H_frac_i), -0.15, 0.15)), 1e-4, ENT_COEF_MAX_i)`；
   - **`full_guard` + `C^1` 势垒（直接由 `log_softmax` 计算，禁止先 clip 概率！）**：
     - `full_guard = mean_{free}(clip((free_mana - 9.65)/0.35, 0, 1) * relu(-logp_gate(1) - 1.2))`（`coef = 0.08 → 0.04`）
     - `b_opt = Σ_{play & n_opt>=2} Σ_{k∈legal(0..5)} 0.5 * relu(log(0.02) - logp_opt(k))² / N_play`（覆盖全 6 槽含技能！）
     - `b_gate = Σ_{free & no_pend} clip((free_mana - 7.5)/1.5, 0, 1) * 0.5 * relu(log(0.01) - logp_gate(1))² / N_free`
   - 总 PPO 损失：`L_ppo = pg_tot - Σ_i ent_coef_i * H_frac_i + c_fg * full_guard + c_opt * b_opt + c_gate * b_gate + 1e-4 * zloss + 0.02 * L_aux_val_long`。
2. **2 阶段 PPG 损失（`ppg_every = 8`，收官阶段 `16`）**：
   - 阶段 1（Anchor）：PPO 结束后用当前 `pa` 冻结 `old_lp = (lp_g, lp_o, lp_t)`；
   - 阶段 2（Aux）：分层精确联合 KL `kd = KL(old_g || g) + p_old_act * (KL(old_o || o) + Σ_{h<4} p_old_o[h] * KL(old_t[h] || t[h]))`；
   - 辅助监督：`0.25 * L_hl_long + 0.15 * L_wdl(masked) + 0.08 * BCE_pos16(opp_hand[256]) + 0.04 * CE(opp_elx[16]) + 0.04 * CE(delta_hp_20step[16]) + 0.05 * BCE_pos12(aux_spatial[144, 8]) + 1e-4 * zloss`；其中 `opp_elx` 桶为 `min(15, floor(16 * opp_elx / 10))`，`delta_hp` 为未来 20 步净塔血变化截断 `[-1, 1]` 均匀分 16 桶（跨局屏蔽），`aux_spatial` 为 `+20t/+40t` 4 通道敌/己地空密度（`pos_weight=12`）；
   - **联合 KL 熔断**：`ppg_post` 计算精确联合加权 KL；若 `kl_total > 0.015` 或出现非有限值，原子回滚 Actor 参数、Adam 矩、更新计数与 RNG！

### 6.3 全量冻结超参总表（Stage 0/1 → Stage 2 → Stage 3 收官）

| 类别 | 参数项 | Stage 1 冷启 (`0 → 0.8B` 帧) | Stage 2 主训 (`0.8B → 4.5B` 帧) | Stage 3 收官 (末 15% 帧) |
|---|---|---|---|---|
| **优化器 (WSD)** | Actor / Critic LR | Warmup `200u → 1.5e-4` | Stable `1.5e-4 → 8.0e-5` | `1-sqrt` Decay → `1.5e-5` + 4-EMA Soup |
| | AdamW `β1, β2, ε, wd, clip` | `(0.9, 0.99, 1e-7, 1e-4, 2.0)` | 同左 | 同左 |
| **PPO & 熵** | `TARGET_ENTROPY` (`g, o, t`) | `(0.105, 0.145, 0.110)` | `(0.105, 0.145, 0.110)` | `(0.085, 0.110, 0.085)` |
| | `ENT_COEF_MAX` (`g, o, t`) | `(0.006, 0.010, 0.010)` | `(0.005, 0.008, 0.006)` | `(0.004, 0.006, 0.005)` |
| | `KL_LIMITS` / Soft-Cap `C` | `(0.020, 0.050, 0.090)` / `(8.0, 4.5, 8.0)` | 同左 | 同左 |
| **防黑洞 & PBRS** | `full_guard_coef` / `p_thresh` | `0.08` / `0.30` (`mana>=9.65`) | `0.08` / `0.30` | `0.04` / `0.30` (永不归零) |
| | `opt` / `gate` `C^1` 势垒 `(p, c)` | `(0.02, 0.006)` / `(0.01, 0.012)` | `(0.02, 0.004)` / `(0.01, 0.008)` | 退火至 `0.0` |
| | `eff_v2` `pbrs_coef` / `ppg_every` | `0.10` / `8` | `0.05` / `8` | `0.0` / `16` |
| **价值 & 先验** | `γ_long, λ_p, λ_v` / `γ_short` | `0.9998, 0.975, 0.99` / `0.985` | 同左 | 同左 |
| | `HostVPrior` 5 块 `lr` / `wd*N_eff` | `0.015` / `(w:10, b:40, A:2, U/V:65)` | 同左 | 同左 |
| | `w_conf` 冷启门禁 | `0.0`（待前瞻配对 Brier 过门禁） | `clip((N_eff-5000)/45000, 0, 1)` | 维持校准门禁（失败自动归 0） |
| **卡组 & 联赛** | 卡组池 & 课程 | `100% classic_core_80` (Std) | 900 池 + `20%` 锚点 + `25%` Mod + `15%` 1-Card 突变 | 同左（锁 Win-Con + `panel17` 0 泄漏） |
| | 2D `Route-D 2.0` (`σ_m, ε`) | 1D / 均衡 | `σ_m=0.05, ε=0.15` 边际保真 | 同左 |
| | 对手配比 / 锐温池 / `Ghost-Drop` | `50/25/15/10` / `35% T=(1,.25,.25)` / `5%` | 同左 + Burst 4 芯剥削脉冲 | 同左 |

---

## 7. 离线公开推理 ABI、导出 `.npz` Schema 与 30 项验收清单

### 7.1 纯公开推理入口与 `早期公开适配器` 协议

```python
# 受信任对局驱动在外部调用 crsim_v2_battle_extract_obs_v4_public 生成公开单席包
# 模型进程永不接触完整引擎句柄或对手私有状态！
def act_obs_v4_public(
    self,
    packed_u32_single: np.ndarray,   # shape (3712,) uint32; [88:104], [368:384], [3200:3712] 强制为 0/0xFF!
    oracle_u32_single: np.ndarray,   # shape (4, 576, 4) uint32 (H1 dense)
    tick: int,
    hand_names: tuple[str, str, str, str],
) -> tuple[int, int, CardAction | None]: ...
```
- **严格校验**：入口强制断言 `packed_u32_single` 三个特权区间全为 `0` / `0xFFFFFFFF`、`len(hand_names) == 4`、无状态（`0` LSTM/RG-LRU 内存）；推理输出 `(gate[2], opt[6], tile[4,576])` FP32，经与现役一致的 `STANDARD = (0.5, 0.5, 0.5)` / `SHARP = (0.85, 0.25, 0.15)` 分头温度采样（使用独立 per-seat SplitMix64 → CPU `torch.Generator` 流）；导出权重 **100% 原味未烘焙 `T=1.0`**！

### 7.2 纯 Actor 导出 `.npz + .json` 精确 Schema（94 个权重键，`critic=0, aux=0`）

- **Sidecar `.json` Manifest 必含字段**：
  `format = "cr_kata_v2_actor_v41"`, `schema_major = 4`, `schema_minor = 1`, `profile ∈ {"apex_18m_e3p2", "apex_20m", "apex_18m_e4_256p3"}`, `update: int`, `actor_param_count`（`18528336` / `21150848` / `17709344`）, `critic_param_count = 0`, `aux_param_count = 0`, `observer_abi_version = 3`, `ghost_horizon`, `ghost_idle_mode`, `schema_sha256`, `static_tab_sha256`, `card_desc_sha256`, `npz_sha256`, `weights_unbaked_t1 = true`, `default_eval_temps = [0.5, 0.5, 0.5]`。
- **`.npz` 必含全部 94 个纯 Actor 权重键（`apex_18m_e3p2`，全部 `float32`，有限值校验）+ 1 个只读表键 `STATIC_TAB` (`[2048, 64] float32`)**：
  - `0_input`（5 键）：`ids [2048,64]`, `ent_in [192,512]`, `dec_in [192,512]`, `dec_slots [24,512]`, `rec_in [192,512]`
  - `1_entity`（20 键）：`pair_w [12,12]`；`{i=0,1,2}` 各 6 键：`n1 [512]`, `qkv [512,1536]`, `o [512,512]`, `n2 [512]`, `gate_up [512,2048]`, `down [1024,512]`；`final_n [512]`（`apex_20m` 多 `i=3` 共 6 键且 `pair_w [12,16]`）
  - `2_grid`（38 键，**不含 `aux_spatial_half`**）：`geo_in_half [48,128]`, `aux_dec_send [512,128]`, `aux_rec_send [512,128]`, `aux_dec_get [128,512]`, `aux_rec_get [128,512]`；`{ex=0,1}` 各 15 键：`ex{ex}_send [512,128]`, `ex{ex}_send20 [512,128]`, `ex{ex}_get [128,512]`, `ex{ex}_b0/{n1_half [128], conv_half [3,3,256,128], n2_half [128], gate_half [256,256], up_half [256,256], down_half [512,128]}`, `ex{ex}_lb_n_half [128]`, `ex{ex}_lb_v4_same [4,4]`, `ex{ex}_lb_v4_opp [4,4]`, `ex{ex}_lb_own_half [256,128]`, `ex{ex}_lb_opp_half [256,128]`, `ex{ex}_lb_row_half [256,128]`；`final_n_half [128]`, `coarse_proj [256,512]`, `up_half [256,64]`
  - `3_plan`（20 键）：`mem_kv [512,1024]`；`{i=0,1}` 各 9 键：`n1 [512]`, `sqkv [512,1536]`, `so [512,512]`, `n2 [512]`, `cq [512,512]`, `co [512,512]`, `n3 [512]`, `gate_up [512,2560]`, `down [1280,512]`；`final_n [512]`
  - `4_heads`（11 键，**不含 `aux_val`, `aux_belief`**）：`fine_sym_dw [3,2,1,32]`, `tile_film [512,96]`, `tile_local [32,32]`, `cf_proj [2,16,32]`, `alpha_phys [2,16]`, `home_half [32,9]`, `opt_u_proj [32,512]`, `opt_cf_proj [2,32,512]`, `opt_compare [1024,512]`, `opt_out [512,1]`, `gate_out [1024,1]`。
- **奇尾与完整性校验**：读取时逐键校验名称集合完全相等（无多余/缺失键）、形状与 `float32` 精确匹配、非有限值为 0、奇尾总参数精准匹配 `actor_param_count`、`STATIC_TAB` SHA-256 与 manifest 一致。

### 7.3 原子断点续训 Schema
在 `wait_step`、H2D 与梯度同步完成后采用 `tmp + fsync + os.replace` 原子提交：保存 `actor_opt (p,m,v,t)`, `critic_opt (p,m,v,t)`, `ema_4_snapshots`, `wsd_lr_state`, `entropy_dual_state`, `pbrs_barrier_schedule`, `vprior_state (w,b,A,U,V,m,v,step,n_eff,w_conf)`, `pfsp_32_meta`, `arch_stats_hierarchical`, `rng_streams`, `schema_shas`。恢复口径明确为**洁净重开局恢复**（清空未闭合半对与未完赛待标注轨迹，确保无跨重启陈旧轨迹污染）。

### 7.4 原版工程 30 项分层硬验收清单

#### A. 本地 `$0` 纯 CPU 引擎与契约验收（12 项，`CUDA_VISIBLE_DEVICES=""`, 内存 `< 2.5 GiB`, 线程 `<= 16`）
1. **`obs_v3` 0 破坏回归（`CR-L02`）**：全部 39 个现有 `CRSIM_V2_API` 符号无损，512 局 `obs_v3` 与现役 DLL 逐字节 `0-diff`。
2. **`CrSimV4Out` ABI & 错误码单测**：`sizeof/offsetof` 与 ctypes 逐项吻合；非法参数/非对齐/越界容量/忙状态精确返回 `-1/-2/-3/-4` 且不推进状态。
3. **`STATIC_TAB[2048,64]` 30+ 盲区全绿单测**：覆盖 318 投射物 L11、299 AOE（163 有伤 + 244 对空）、28 远程溅射、4 张 `dps=0` + Hunter 10×、7 张混合防空、27 张亡语、4 种塔兵、`FirespiritHut`、`Tombstone_hero`、`Mortar min_r=3500` vs `Xbow=0`、`MergeMaiden 229/230`、`Mirror` 等级解析，单次 `symlog10`。
4. **48 槽先聚合再选槽 & 目标边重映射测试**：构造 `Arrows` 30 箭 + 25 单位极端人海，确认 `0` 单位被挤丢、`target_plus1` 100% 精准映射、双镜像置换 `edge'[π(i)] = π(edge[i])`。
5. **Ghost 消失槽 `0xFFFFFFFF` 边界单测**：验证所有消失/越界实体写入 `0xFFFFFFFF`、解包 `ok_tau == False`、绝无 `65.535` 伪坐标。
6. **公开队尾 6-Perm 字节一致测试**：对 `queue[1..3]` 全 6 种置换，公开 `packed_u32` 与 `oracle_u32` 逐字节 `0-diff`。
7. **`EffectOracle` 8 类机制 vs `ActionGhost` 量化对拍**：静态无干扰场景下火箭(`87t/342`)、火球(`59t/159`)、万箭(`41/45/49t`)、滚木桥头(`77t/35`)、虚空 3 档(`2088/1005/504` vs 塔 `291/153/105`)、地震(`3.5×` 建筑)、雷电 Top-3 逐轮重选、护盾不穿透、迫击炮内圈/连弩无内圈、克隆 `wakes_king=0` 全部**整数 `0-diff`**；移动目标 `t+20..60` 命中集 `IoU >= 0.90`、伤害中位相对误差 `<= 5%`。
8. **`H1 == H2-Card` 无损逐比特 `0-diff` 单测**：覆盖 5 档桶含满载回退，断言 `np.array_equal(o_h1, unpack_h2_card_onchip(u, o_h2c))` 且无卡被丢弃。
9. **三层负向隐私隔离测试（L1 引擎扰动 + L2 特权槽投毒 + L3 训练/部署逐层比）**：Actor 全部 logits/aux `0.0` 差，Critic 必须响应。
10. **`ROLE_CHIP` 与 Type-II 哈达玛排列枚举单测**：在 `E=2, 4, 128` 上验尽所有 `(c, j, s)`，验证学习前缀精确 `0..L-1`、动作逆映射 0 错位、SP 与非 SP 起手/队列一致、`fault` 与 `draw` 分离。
11. **`eff_v2` PBRS 4 条单调性 & B4-Free 截断安全单测**：掉残塔严格负奖励、`1-0` 残血 `+725 > 0`、`90/10` 反向爆冷 `y = -1.0`、含和 WDL 先验 `EV == p` 误差 `< 1e-4`、`λ=1` 完赛回报与总 V/残差递推最大差 `< 1e-14`（FP64）。
12. **`隔离检查` AST 零泄漏扫描**：`训练包` 全部 `.py` 文件 `0` 违规且 5 条注入负例 100% 捕获。

#### B. 本地 `$0` CPU-4 虚拟芯全量模型与算法不变量验收（10 项）
13. **`@custom_vjp` 数值 VJP 精确性**：`conv_d1_g1`, `conv_d1_g4`, `conv_d2_g1`, `bmm` 反向误差全部精确 `0.0`。
14. **AdamW 后精确 X-镜像等变与偶宽 `col0` 清零**：1 步真实非零 AdamW（`home_half_moved > 1e-4`）后，FP32 `gate/opt <= 5e-6`, `tile_odd/even <= 1e-5`, `even_col0_max_prob == 0.0`；另测整数包双镜像 + 独立 BF16 KL。
15. **零配分函数泄漏检验**：施加常数平移 `+7.31` 于 `tile_raw`，`opt/gate` 最大差 `< 5e-6`。
16. **A1 桥河口袋反致盲检验**：敌左塔 `100 HP` vs 右塔 `3,000 HP`，`a1_blind_rows_of_32 == 0`, `bridge_min_diff > 1e-3`, `bridge_grad_norm > 5e-3`。
17. **A2 分路灵敏度检验**：`a2_critic_lane_diff > 0.01`、`a2_critic_mirror_err <= 5e-6`、`critic_3head_antisym <= 5e-6`、`a2_actor_pending_lane_diff > 0.01`、`a2_actor_recent_lane_diff > 0.01`。
18. **A3 真实完整 16 通道 Step-0 先验测试**：火球敌半场命中 `> 70%` 且己方空地 `< 8%`；防守骑士 `crossfire - pocket > 1.0` 且 `pocket - splash > 1.0`。
19. **解耦三头 PPO + `full_guard` + `C^1` 势垒 + 熵双控器单测**：验证全局分母、空掩码安全 dummy、高于地板势垒 `== 0.0`、黑洞 `3e-5` 恢复 `> 10.0`、全 4 芯整批与微批梯度误差 `< 1e-5`。
20. **2 阶段 PPG 联合加权 KL 熔断回滚单测**：人为触发 `kl > 0.015` 验证参数/Adam 矩/步数/RNG 100% 原子恢复。
21. **`FullHostVPrior` + 2D `Route-D 2.0` + 1-Card 突变单测**：全 5 块 `w, b, A, U, V` 全部非零更新、`Z + Z^T == 0.0`、边际保真与 100% `assert_generated_deck` 零泄漏。
22. **HLO 静态门禁 + 断点原子恢复 + `.npz` 纯 Actor 往返测试**：微批 `n_while == 0`, `n_f32_dots == 0`, `n_allreduce == 0`；断点保存恢复一致；导出 `.npz` 94 键逐位往返且 `critic=aux=0`。

#### C. 本地 RTX 4060 部署适配器实跑验收（2 项，仅此两项允许本机单进程调用 GPU 评测）
23. **`早期公开适配器` 随机权重 4 局实战冒烟**：`act_obs_v4_public` 单步延迟 `< 5 ms`（GPU）/ `< 60 ms`（CPU 公平面板），`4` 局全流程 `0 faults / 0 timeouts / 0 illegal actions`。
24. **官方 `STANDARD (0.5)` 与 `SHARP (0.85, 0.25, 0.15)` 协议兼容性测试**：固定种子可复现，未烘焙权重双协议输出合法且无 `NaN`。

#### D. 真机 `v5e-4` Day-0 G0 生产启动硬门禁（6 项）
25. **端到端哨兵格防常量折叠验证**：真实 `step_v4 → H2-Card → H2D → 环 → PPO → PPG` 全链哨兵 `word0` 与 `logit_delta > 0.5` 一致。
26. **16 步连续全量生产吞吐门禁**：`Apex-18M-E3P2 + DualLane 2L×2ep + H2-Card + H=60` 实测连续有效吞吐 **`>= 11,500 sd/s`**（参考 R2B 原型 `13,049.3 sd/s`），报告 `p50/p95/p99`、最慢芯与分解等待。
27. **保守峰值 HBM 门禁**：四芯最大 `peak_in_use + peak_reserved <= 11.0 GiB / 15.75 GiB`（参考 R2B `8.31 GiB`）。
28. **严格 On-Policy 门禁**：全 16 步 `max_mb0_k3 <= 1e-4`、`0` `NaN/Inf`、`0` 未记录 `fault`。
29. **3 分钟同代码升档复核**：在同一生产代码上各跑 16 步对比 `Apex-18M-E3P2` vs `Apex-20M` 以及 `H=60` vs `H=80`，按真实墙钟与余量拍板首周正式档位。
30. **GCS 断点续训真机演练**：在真机上中断并从 GCS 断点重启 4 步，确认优化器、先验、32 槽池与吞吐零回归后正式进入 Day 1–7 长期主训！
