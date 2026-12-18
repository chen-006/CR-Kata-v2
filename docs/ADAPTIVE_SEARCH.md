# 按时间搜索 · Adaptive Apex

[单局入口](../bt512/adaptive_bot.py) · [搜索代码](../runtime/adaptive_search.py) · [固定 64 / 128 次](DEEP_SEARCH.md) · [English setup](SEARCH.md)

**单局用 `bt512/adaptive_bot.py`，默认每步 250ms。** 宿主只指定用时。程序在赛前测量推理速度，比赛中根据实时耗时决定这一手能比较多少个落点、继续推演几层。在根策略选择等待时直接返回，不会把每步都拖到截止时间。

**Quick start in English.** Follow the [build instructions](SEARCH.md#install), then use `bt512/adaptive_bot.py`. Set `KATA_MS` before importing the module. One seat uses a spawned worker by default. Instantiate it under a Python main guard, before the game clock starts. Submit one public V4 packet per five ticks starting at zero. Use `decide` for one-based options and `(0, 0)` for WAIT, or `act` for the Wave-3 interface. Pass `started_ns=time.monotonic_ns()` captured before observation extraction to charge that time as well. See the example below. The host stops waiting by 220 ms at the default setting. Test on your deployment hardware because process scheduling and external overhead can still delay the caller. The optional `--adaptive` export includes the weights, simulation tables, search library and runtime.

## 准备与运行

使用 Python 3.10+、PyTorch、NumPy 和支持 x86-64-v3 的 CPU。以下命令在仓库根目录运行。从源码安装时先下载已发布的权重和数据表，再用 g++ 或 MinGW-w64 编译搜索库。

```sh
python -m pip install -r requirements-eval.txt
python scripts/fetch_search_weights.py
python scripts/build_search.py -j 2
```

离线包已经带 Linux x86-64 和 Windows x64 的搜索库和裁判库。可用 `python scripts/fetch_search_weights.py --verify-only` 校验五个权重和数据文件。接入已有 V4 公开观测的宿主只需搜索库。源码版跑测试、对战、复盘还要[编译原版裁判库](SEARCH_CN.md#准备)。

```python
from contextlib import closing
from time import monotonic_ns
from bt512.adaptive_bot import Bot

def run_game(read_public_packet, play, side, seed):
    with closing(Bot()) as bot:
        bot.reset(side=side, seed=seed)
        while True:
            start = monotonic_ns()
            packet = read_public_packet()
            if packet is None:
                break
            words, effects = packet
            slot, tile = bot.decide(words, effects, started_ns=start)
            play(slot, tile)
```

从 `if __name__ == "__main__":` 下调用 `run_game`，其中读包和出牌函数由宿主提供。模型加载、建进程和预热在开赛前完成。若读包操作包含等待服务器发来下一步的时间，请在收到数据后开始计时。可在多场对局间复用单席进程，每局重新 `reset`。同一席按顺序输入每一帧的公开包，不能跳过等待帧。

- `words` 为 `uint32[3712]`，`effects` 为 `uint32[4,576,4]`。使用 [Schema 4.2](OBSERVER_ABI_4.md)，ghost horizon 为 60，idle mode 为 1。
- `decide` 返回一基槽号和格子号。等待为 `(0,0)`，出牌为 `(1..4, y*18+x)`，技能为 `(5..6, 0)`。Wave-3 的 `act` 使用零基槽号，等待为 `None`。**同一帧只调用一个接口**。
- 临时缩短这一帧的用时可传 `time_ms=140`。临时限制评估次数可传 `evals=64` 或 `evals=128`，本步执行固定次数模式并保留时限。`evals=0` 只用原策略，继续更新公开历史。下一帧恢复自适应。
- 直接使用运行时可传 `SearchConfig.adaptive(time_ms=250, fast_fp16=True)` 给 `IsolatedSeat` 或 `SearchEngine`。示例的 FP16 仅适用于 CUDA。多局共享 `SearchEngine` 时，每局用独立的 `engine.new_seat(...)`，结束时先关闭各席再关闭引擎。

## 环境变量

在加载入口模块前设置。只要求按时返回时，保留单局默认配置。

| 变量 | 默认值和作用 |
| --- | --- |
| `KATA_MS` | 250，范围为大于 0 到 250 毫秒。时间包括根策略、模拟、额外推理和进程通信 |
| `KATA_DEVICE` | 优先 CUDA，启用快速 FP16。无 CUDA 时用 CPU |
| `KATA_BATCH` | 1。设置成多席并发数时，在同一进程合并推理请求，每席单独维护公开状态 |
| `KATA_GUARD` | 单席为 1，启用独立计时进程。多席为 0，使用进程内软时限。强制设为 1 时只能有一席 |
| `KATA_SIM_WORKERS` | 单席 2，多席 1，每席可用 1 到 8 个并行模拟线程 |
| `KATA_THREADS` | 独立进程中的 PyTorch 线程数，CPU 默认 4，CUDA 默认 1。同进程模式由宿主管理线程 |
| `KATA_BF16` | 默认 0。支持快速 BF16 的 CPU 可设为 1，可能改变动作 |

独立进程先给宿主一个可执行的根动作，每完成一次更好的比较再更新。宿主最多等到起点后的 `min(220, 0.96 × KATA_MS)` 毫秒。如果最终结果来迟，宿主采用截止前到达的最新选择，记为 `host_checkpoint`。连根策略也没收到时返回等待，记为 `host_timeout`。下一帧只把宿主真正执行的出牌写回公开副本。独立进程要在可导入的 Python 模块中使用，交互式环境或不能启动子进程的评测器可选择 `KATA_GUARD=0`。

工作进程按剩余时间的 95% 搜索。同进程自适应模式的内部目标为 `min(225, 0.95 × time_ms)` 毫秒。多局共享时需给调度和取观测留出余量。宿主本身被系统暂停、设备卡顿、外部读写均可能导致超时，实测最大值不构成硬实时保证。

## 搜索过程

1. 开赛前在实际推理线程上测量策略头、价值头的多个批量，预热 CUDA 图。每席根据近期的排队时间、推理时间和模拟速度修正预计成本。
2. 保留 `gate_sharp` 的等待与斩杀判断。需要出牌时，先保留采样动作，再按卡牌与落点先验生成不同的合法候选。默认每层向前模拟 35 tick。
3. 每批先评估根落点，再对高分支预测下一手，优先争取完成三层。对方 8 张牌尚未全部公开时只推演己方续招。全部公开后，交替推演对手和己方，最长五层、175 tick。第四、五层的估值权重减半，降低远期预测误差的影响。对手手牌按公开历史推测。
4. 时间充足时继续比较新落点。每批根候选最多 64 个，每层续招最多保留 16 条分支。**总评估次数可以超过 128**。已完成的深层比较会保留到下一批达到相同深度，模拟到胜局可优先结束。慢 CPU 可能先交回 4 或 6 个落点的结果。等待、斩杀、候选不足、预算将尽时提前结束。
5. 实际使用完整 Apex 策略头和价值头，不需要轻量 Q 模型。`last_evals` 记录及时收回的额外网络样本数，排除根策略、CUDA 填充与迟到的样本。`last_policy` 是其中用于预测续招的样本数。`last_roots`、`last_waves`、`last_depth` 分别表示已评估的根落点数、开始的批次数和选中动作对应的深度。`reason`、`stop_reason` 记录返回与停止原因。公开状态一旦失步，本局回退到原策略。

## 复测与导出

以下对战只用本体 `gate_sharp`。CUDA 单局示例可将 `--device cuda --threads 1 --graph 1` 换成 `--device cpu --threads 4`。每次使用新的输出目录。

```sh
python -m unittest discover -s tests
python scripts/kata_duel.py --adaptive --time-ms 250 --isolated --device cuda --threads 1 --graph 1 --envs 1 --workers 1 --sim-workers 2 --trace --split test --seed 925246 --pairs 2 --offset 0 --out runs/auto
python scripts/audit_search_replay.py runs/auto --out runs/auto/audit.json
python scripts/profile_adaptive.py runs/auto --device cuda --budgets 80 140 200 250 --out runs/scale.json
python scripts/export_search_bot.py runs/portable --adaptive --time-ms 250
```

`profile_adaptive.py` 从已有的限时对局中选出尝试搜索的回合。独立裁判重放双方实际行动，各预算依次获得相同的公开观测与采样状态，轮换先后顺序。提议的动作不改变后续局面。输出包括观测 SHA-256、每步深度、实际评估数和从进入 `decide` 开始的用时。它测量的是进程内用时，测试完整宿主开销时请用单独的计时进程。

导出时默认包含本平台的搜索库。已构建两个平台的库时可追加 `--target both`。发布时将 `bot.py` 连同相邻目录一起复制。多局并发可用 `--batch 4`，单席同进程可用 `--shared`。需要固定评估次数时，仍可用 `bt512/deep_bot.py` 或独立的 `--evals 128 --deep` 导出。

## 四对手实测

**T4 换边 64 局，53 胜 11 负。以本体为 0，局部估计 +196.84 BT，95% 配对重采样区间 +111.71 到 +315.70。** 对三强合计 40/48，本体同开局 32/48。相对本体多赢了 8 局，主要增益来自 R3 和 PPO。对 Golem 少赢 2 局。现有数据不足以确认 +300 BT。

| 对手 | 自适应胜局 | 本体同开局胜局 | 胜局差 | 决策步数 | 决策 P99 | 判定峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 本体 gate_sharp | 13/16 | — | — | 14,937 | 192.5ms | 211.6ms |
| Golem | 10/16 | 12/16 | −2 | 14,789 | 192.8ms | 312.0ms |
| Kata R3 | 14/16 | 10/16 | +4 | 15,787 | 191.4ms | 210.8ms |
| 公开 PPO | 16/16 | 10/16 | +6 | 12,764 | 188.7ms | 212.6ms |

直战本体使用默认独立进程，时限 250ms。三强主样本使用四席同进程共享 GPU，内部预算 220ms，外部 250ms。[共 58,277 步](data/adaptive_timing.json)，其中一次超过 250ms。Golem 开局编号 4 红方在 tick 3280 完成了第一层 16 个落点的比较，等待后续价值预测时超时。该局原本就负，严格判罚前后的总分相同。为控制尾部延迟，交付版的单局入口和 `deep_wave.py --adaptive` 都默认用独立进程，复测四席压力需要显式加 `--shared`。

**默认单局复测**选取出现超时的开局编号 4，对三强各换边两局。[这 6 局共 5,138 步](data/adaptive_guarded.json)，含取观测和适配的外层峰值为 209.4ms，无超时。Golem 原先超时的红方复测最慢 197.7ms。开局相同，后续出牌和局面可以不同。以下结果单列，不替换 64 局中的任何一局。

| 对手 | 单局复测得分 | 步数 | 外层峰值 |
| --- | ---: | ---: | ---: |
| Golem | 2/2 | 1,442 | 209.4ms |
| Kata R3 | 2/2 | 2,254 | 203.3ms |
| 公开 PPO | 2/2 | 1,442 | 209.3ms |

在和 [Apex 128](DEEP_SEARCH.md) **完全对应的 30 个席位**上，自适应版 25 胜，固定版 24 胜。按本体、Golem、R3、PPO 的顺序，胜局差为 +1、−1、+1、0。只在共同样本上联合拟合，两者相差 +37.61 BT，配对区间为 −163.08 到 +259.71。两次部署在并发、计时保护、数值实现和内部时限上有差异。样本还不足以确定两版的强弱次序。

**English summary.** The local estimate was +197 BT relative to the released policy, with a paired 95% interval of +112 to +316. The adaptive bot won 13/16 direct games using the single-seat worker. It won 40/48 against three examiners under four-seat shared inference, compared with 32/48 for the release on the same openings. One shared decision took 312.0 ms in a loss. On a six-game rematch with the default isolated worker, all 5,138 steps were below 250 ms including observation extraction. The peak was 209.4 ms. This repeat was excluded from the rating. The two deployments scored 25/30 and 24/30 on the overlap with the fixed 128 version. These small experiments do not establish a reliable advantage over fixed 128 or a +300 gain on the official ladder.

## 同一局面，机器越快能多搜多少

在 60 个真实出牌时机重放相同的公开包和采样状态。每个预算都跑完全部 60 个位置，未完成第一批的按 0 次计算。CPU 为 4 线程 FP32，T4 为快速 FP16。表中是单席进程内的实测值，包括根策略耗时。独立进程会额外预留通信和调度时间。

| 每步预算 | CPU 平均评估数 | T4 平均评估数 | T4 达到三层 | CPU 最慢 | T4 最慢 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80ms | 0.07 | 11.43 | 0/60 | 77.0ms | 79.8ms |
| 140ms | 2.50 | 17.20 | 38/60 | 133.2ms | 132.3ms |
| 200ms | 6.23 | 28.03 | 53/60 | 190.6ms | 190.2ms |
| 250ms | 8.40 | 35.47 | 55/60 | 225.5ms | 224.7ms |

T4 在 250ms 下的平均额外评估数约为这台 CPU 的 **4.2 倍**。重测同一批时平均为 35.07 次，另取 106 个局面时为 38.19 次。机器、精度和对局阶段都会影响结果。4 线程 CPU 的两次独立进程实战共 6 局，对本体 4 胜 2 负，6,029 步最慢 229.8ms。CPU 测试单列，不进入 T4 的拟合。

对本体的 T4 实战中，605 次搜索平均完成 56.22 次额外评估，590 次至少达到三层，96 次达到五层。三步超过了 128 次，分别为 144、148 和 164 次。164 次那一步用了 207.6ms，分四批比较了第一层落点。148 次那一步用了 199.4ms，推进到第三层。搜索次数同时反映广度和深度。

## 计分方法与复算

只用 `gate_sharp`、`golemsmash_latest`、`kata_r3_102m_u2300`、`cr_rl_public_ppo_724m`。每位对手八组开局，每组交换双方各打一局。另取本体对三强同开局同席位的 48 局归档连接评分。固定本体为 0，按 [Bradley–Terry 方法](DEEP_SEARCH.md#局部-bt-的复算)拟合，自由参数使用标准差 400 的独立零均值正态先验。按对手分组，将同一开局的两边及全部版本一起重采样 5,000 次。以下命令只需 Python 和 NumPy。

```sh
python scripts/deep_rating.py --adaptive docs/data/adaptive_matches.jsonl
python scripts/deep_rating.py --adaptive-vs-128 docs/data/adaptive_common.jsonl
```

`strict` 将候选任意一步达到 250ms 的局计负，`raw` 保留原始比赛结果。本体的历史归档直接使用原始胜负。对本体用 `test` 分区和种子 925246，单席从进入 `decide` 开始计时。T4 上候选使用快速 FP16。直战本体使用 FP32，因为 T4 不支持原生补偿 BF16。对三强采用 Wave-3 调度和裁判外层时钟，包含取观测与转换动作。T4 缺少 R3 所用的原生 BF16 矩阵乘法路径，使用 BF16 输入舍入、FP32 乘加和关闭 TF32 的兼容方式。Windows 版摘要裁判在 Wine 下运行，配合 Linux V4 裁判。局部估计不能加到正式 BT512 榜单成绩上。

三强需要另外安装兼容的 CR-BT512 Wave-3 环境。以下以开局编号 4 为例，`BT` 指向含 `clash-royale` 的评测包根目录。单局命令使用交付版默认配置。第二行用于复现并发压力条件，完整的四轮依次使用 `--offset 0`、`2`、`4` 和 `6`，每轮请更换输出目录。

```sh
python scripts/deep_wave.py --bt "$BT" --adaptive --pairs 1 --offset 4 --out runs/solo4
python scripts/deep_wave.py --bt "$BT" --adaptive --shared --ms 220 --workers 1 --pairs 2 --offset 4 --out runs/shared4
```

用独立裁判重放 16 局直战，全部胜负一致。双方共 29,874 个公开包均顺序同步。抽查的 3,611 个局面中，合法落点、牌、塔血、费用与已见牌一致，单位摘要有 1 处差异，3,397 个完整包逐字相同。搜索副本存在近似误差。另用 1,280 个公开包、67 次出牌和 1,488 个分支结果对比 Windows 与 Linux 搜索库，结果一致。Windows 搜索库通过 Wine 验证，未在原生 Windows Python 上跑完整对局。
