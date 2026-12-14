# Dual-AI for STS2 (`toy-spire`)

验证 **分层双 AI + 代理评估器（Hierarchical Dual-AI + Surrogate Evaluator）** 架构在类《杀戮尖塔》肉鸽卡牌游戏（以及《杀戮尖塔 2》Act 1a Overgrowth 真实机制）上，是否能系统性击败 **端到端稀疏/塑形奖励 Flat PPO** 基线。

核心关注点不仅是整体通关率（Win Rate），更是解决 Flat RL 常见的**微观粗糙操作（Sloppy Micro-Play）**问题：
- 漏斩杀（Missed Lethal）
- 严格出牌顺序错误（Ordering Errors，如先打攻击后打 `Bash`/`Flex`，先打 `Body Slam` 后叠甲，浪费 `Double Tap`）
- 高胜率对局中的多余掉血（High-Win-Rate Redundant HP Loss）
- 特殊机制适配（如 STS2 中 Vantom 的 `Slippery`、Bygone Effigy 的 `Slow`、`Molten Fist` 倍增易伤等）

---

## 1. 核心架构概览

```text
                    +-------------------------------------+
                    |      Macro AI (pi_macro)            |
                    |  选牌 / 路线 / 营火升级或回血 / 商店   |
                    +------------------+------------------+
                                       |
         1. 查询候选构筑/路径评估         |  2. 按当前血量/药水/后续节点
         (deck, relics, hp, pots, ...) |     下发 ShadowPrice(w_hp, w_pot, w_risk)
                                       v
+----------------------------------+   |   +------------------------------------------+
|   Surrogate Evaluator (M_eval)   |   |   |  Combat AI (pi_combat) + Lethal Solver   |
|  预测 CombatTelemetry:            |   +-->|  条件化 PPO 策略 (conditioned on SP)     |
|  - win_prob / mean_hp_loss       |       |  可选 1-turn 确定性斩杀短路求解器          |
|  - p90_hp_loss / mean_pot_used   |<------+  每场战斗后真实 rollout 反哺蒸馏 M_eval   |
+----------------------------------+       +------------------------------------------+
```

### 训练范式：异步 EM 循环（Anti-Collapse Schedule）
为避免 Macro 与 Combat 同步训练导致的非平稳与模式坍塌，训练严格分阶段交替冻结（详见 [EXPERIMENTS_PROTOCOL.md](EXPERIMENTS_PROTOCOL.md)）：
1. **Phase 0 (Warmup)**：在随机多流派卡组与随机 `ShadowPrice` 上预热 `pi_combat`。
2. **Phase 1 (Surrogate Distillation)**：冻结 `pi_combat`，对其做蒙特卡洛 rollout 蒸馏 `M_eval`。
3. **Phase 2 (Macro Optimization)**：冻结 `pi_combat` 与 `M_eval`，利用 `M_eval` 评估前瞻收益训练 `pi_macro`。
4. **Phase 3 (Real Verification & Diversity Injection)**：用真实 `pi_combat` 验证 `pi_macro` 抓出的卡组，记录 **Surrogate Exploitation Gap**，并以 `70% Macro 卡组 + 30% 变异/流派注入卡组` 混合微调 `pi_combat`，循环迭代。

---

## 2. 仓库目录结构

```text
.
├── AGENTS.md                       # 核心架构契约与编码规范（继续开发必读！）
├── TOY_SPIRE_SPEC.md               # Toy Spire v0.1 环境规则与数值设计规范
├── EXPERIMENTS_PROTOCOL.md         # 对比模型定义、异步 EM 流程与微观诊断指标
├── pyproject.toml                  # Python 3.11+ 依赖配置（仅 numpy / torch / pytest）
│
├── env/                            # Toy Spire 独立游戏环境（严禁导入 torch / agents）
│   ├── contracts.py                # 跨模块契约: ShadowPrice, CombatTelemetry, 动作编码(37)
│   ├── cards.py                    # 16 张核心卡（含升级版共 32 编码）
│   ├── potions_relics.py           # 药水与遗物定义
│   ├── enemies.py                  # 5 个约束马尔可夫敌人（含 Gremlin Nob, Mini Guardian）
│   ├── combat.py                   # 单场战斗状态机（@dataclass(slots=True) + fast clone）
│   └── run_env.py                  # 10 层完整爬塔局环境（支持 Ascension 0..10）
│
├── agents/                         # 所有策略网络、训练器与求解器
│   ├── combat/
│   │   ├── features.py             # 战斗观测特征提取（含 ShadowPrice 条件编码）
│   │   ├── policy.py               # CombatPolicyNet（手牌嵌入 + 全局特征 + action mask）
│   │   └── ppo.py                  # 透明纯 PyTorch Combat PPO 训练器与多样卡组生成器
│   ├── solver/
│   │   └── lethal_solver.py        # 1-turn 确定性斩杀分支定界求解器 & 出牌顺序检测器
│   ├── surrogate/
│   │   └── model.py                # 代理模型 M_eval（MLP 预测 CombatTelemetry）
│   ├── macro/
│   │   └── policy.py               # MacroPolicy（结合 M_eval 评估选牌/营火/商店/路线）
│   └── baseline/
│       └── flat_ppo.py             # Flat E2E PPO 基线（支持稀疏奖励与固定 HP 塑形奖励）
│
├── eval/                           # Toy Spire 实验入口、评估指标与对局回放
│   ├── metrics.py                  # 诊断指标（胜率/漏斩杀/顺序错/冗余掉血/ShadowPrice 敏感度）
│   ├── trace.py                    # 人类可读的 10 层对局文本回放器
│   ├── run_experiment.py           # 端到端对比实验主脚本（smoke / medium / full）
│   └── train_a10.py                # Ascension 10 深度收敛训练与对比脚本
│
├── sts2_minitest/                  # Slay the Spire 2 (Act 1a Overgrowth) 真实机制验证
│   ├── env_sts2.py                 # STS2 铁甲战士 80HP + 真实卡牌(Breakthrough/Molten Fist等) + 真实敌人(Bygone Effigy, Vantom)
│   └── run_sts2_minitest.py        # STS2 Overgrowth Dual-AI vs Flat PPO 基准测试脚本
│
└── tests/                          # 单元测试套件（当前 26 个测试全部通过）
    ├── test_env_rules.py           # Toy Spire 战斗边界规则、状态机与吞吐量测试
    ├── test_solver_and_pipeline.py # 斩杀求解器、ShadowPrice 响应与端到端冒烟测试
    └── test_sts2_minitest.py       # STS2 Overgrowth 环境规则（Slippery/Slow/Wound等）测试
```

---

## 3. 环境安装与快速开始

### 3.1 环境准备
需要 **Python 3.11+**，项目刻意不引入重型 RL 框架，仅依赖 `numpy`、`torch`、`pytest`：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy torch pytest
```

### 3.2 运行测试套件
验证环境规则、求解器与 STS2 机制（CPU 上约 2 秒内完成）：

```bash
pytest -q
```

### 3.3 运行 Toy Spire 对比实验
支持 `smoke`（CPU < 2 分钟快速验证）、`medium`、`full` 三档规模，以及 `--ascension 0..10`：

```bash
# 快速冒烟测试（Baseline Sparse / Baseline Shaped / Ours-Lite / Ours-Full）
python -m eval.run_experiment --mode smoke --ascension 0

# 中等/完整实验
python -m eval.run_experiment --mode medium --ascension 0
python -m eval.run_experiment --mode full --ascension 5

# Ascension 10 专项训练与对比
python -m eval.train_a10
```

### 3.4 运行 STS2 Overgrowth (Act 1a) 真实机制 MiniTest
```bash
python -m sts2_minitest.run_sts2_minitest --ascension 9
```

---

## 4. 交接给其他 AI / 跨机器继续开发指南

如果你在新机器上让其他 AI 助手继续开发，建议按以下顺序引导它：

### 4.1 必读规范文档
1. **[AGENTS.md](AGENTS.md)**：项目的最高架构契约（数据接口、性能底线、解耦规则）。
2. **[TOY_SPIRE_SPEC.md](TOY_SPIRE_SPEC.md)**：Toy Spire 卡牌、敌人、状态结算精确规则。
3. **[EXPERIMENTS_PROTOCOL.md](EXPERIMENTS_PROTOCOL.md)**：实验对比公平性协议、EM 循环与 5 项微观诊断指标。

### 4.2 必须遵守的硬性工程约束
- **性能与内存**：所有环境状态使用 `@dataclass(slots=True)`，并提供高速 `clone()`（目标单核 ≥ 3,000 combat steps/sec）。
- **严格确定性**：所有环境随机性必须通过显式传入的 `rng: np.random.Generator` 完成，禁止使用全局 `random` 或 `np.random`。
- **严格解耦**：`env/` 目录下禁止出现任何 `torch` 或 `agents/` 的导入。
- **跨模块数据契约不可随意破坏**（若修改须同步全部模块）：
  - `ShadowPrice(w_hp, w_pot, w_risk)` 与战斗终止奖励公式（含 `Burning Blood` 战后回血）。
  - `CombatTelemetry(win_prob, mean_hp_loss, p90_hp_loss, mean_pot_used)`。
  - 37 维离散战斗动作空间（`0..29` 手牌×目标，`30..35` 药水×目标，`36` 结束回合）+ 布尔 `action_mask`。

### 4.3 当前已知的跨机器可移植性注意点
目前有两处脚本保存 checkpoint / trace 时使用了原开发机的绝对路径，跨机器运行前建议先改为相对路径或 CLI 参数：
- `eval/train_a10.py`（保存 `a10_dual_ai.pt` 与 `.trace_a10.txt`）
- `sts2_minitest/run_sts2_minitest.py`（保存 `.trace_sts2.txt`）

### 4.4 后续可扩展方向
- **代码统一与重构**：将 `sts2_minitest/run_sts2_minitest.py` 中内联的训练/策略代码抽象复用 `agents/` 的通用组件，并支持灵活的卡牌/敌人配置表。
- **STS2 完整化**：扩充 STS2 卡池、更多 Act 1/2/3 敌人、遗物、事件节点以及多角色支持；补齐针对 STS2 新机制（如 `Slippery`、`Slow`）的 1-turn Lethal Solver。
- **真实游戏接入**：将 `ShadowPrice` + `CombatTelemetry` + `pi_combat`/`M_eval`/`pi_macro` 封装为独立推理服务，对接 STS2 Mod / 通信桥接层。
- **训练加速与多核并行**：向量化环境采样、GPU 批量训练、实验日志/TensorBoard 与多种子统计显著性评测。
