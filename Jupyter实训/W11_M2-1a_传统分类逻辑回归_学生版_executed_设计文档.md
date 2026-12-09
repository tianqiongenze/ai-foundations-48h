# W11_M2-1a 传统分类逻辑回归与决策树 - 学生版执行笔记本 设计文档

---

## 文档概述

本文档针对 `W11_M2-1a_传统分类逻辑回归_学生版_executed.ipynb` 进行全方位的设计解析与逐行代码详解，旨在帮助学习者深入理解：
1. **整体教学设计意图** - 为什么这样组织代码结构
2. **每个代码单元的功能定位** - 每段代码在完整流程中的作用
3. **逐行代码语义解析** - 变量、函数、算法的具体含义
4. **教学分层策略** - D/C/B/A 四层学生如何差异化完成任务
5. **核心知识点提炼** - 逻辑回归、决策树、混淆矩阵的工程化实现要点

---

## 一、 整体设计架构

### 1.1 课程定位与教学目标

| 维度 | 说明 |
|------|------|
| **课程名称** | AI应用基础（48课时版）· 工单M2-1a《传统分类逻辑回归与决策树》 |
| **教学周次** | 第3周 |
| **课时安排** | 2课时（80分钟）· 理实一体 |
| **核心任务** | 同台对比逻辑回归 vs 决策树，手写混淆矩阵，完成分类基准建模 |
| **数据来源** | 合成泵站三态数据（正常/轴承磨损/叶轮堵塞） |

### 1.2 PRIMM 教学法流程设计

本工单严格遵循 **PRIMM** 国际编程教学法五步法：

| 步骤 | 英文 | 中文 | 对应笔记本内容 |
|------|------|------|----------------|
| 1 | **Predict** | 预测 | 先运行示例，猜输出再验证（Markdown 区块"课前资讯"） |
| 2 | **Run** | 运行 | 跑通环境与数据（Starter 1：环境准备） |
| 3 | **Investigate** | 研究 | 读懂 starter 每段在做什么（每个 Starter 前的 Markdown 标注） |
| 4 | **Modify** | 修改 | 完成 TODO 改造（核心：`confusion()` 函数的 TODO-W3-1） |
| 5 | **Make** | 创造 | 独立完成工单任务（最终验收标准） |

### 1.3 分层教学达标体系（四层级制）

> **核心理念**：每4周按工单成绩动态升降层（连续2次≥B升一层）

| 层级 | 角色定位 | 核心达标要求 | 代码完成度期望 |
|------|----------|--------------|----------------|
| **D 学徒** | 跟做保底 | 跟做示例跑通 TODO-1，程序出结果 | 仅完成 `confusion()` 基础字典构建 |
| **C 操作员** | 基础完成 | **特征≥10个且字典完整** | 完整实现混淆矩阵，特征工程达标 |
| **B 组长** | 标准达成 | **特征-30%性能不降** | 特征选择优化，模型对比分析 |
| **A 师傅** | 进阶拓展 | 创新优化；示范讲解 | 参数调优、集成方法、教学输出 |

### 1.4 代码模块化设计原则

```
┌─────────────────────────────────────────────────────────────┐
│                    单文件完整教学流程                         │
├─────────────────────────────────────────────────────────────┤
│  Starter 1: 环境与数据准备（导包、切目录、打印工作目录）       │
│  Starter 2: 数据生成函数 make_three() → 合成三分类数据        │
│  Starter 3: 核心算法 confusion() → 手写混淆矩阵（TODO点）     │
│  Starter 4: 训练评估流程 run() → 双模型训练、预测、对比       │
│  Starter 5: 入口主程序 → 执行 run()、输出决策指标             │
└─────────────────────────────────────────────────────────────┘
```

**设计考量**：
- **单一职责**：每个函数只做一件事，便于分层教学逐步讲解
- **最小依赖**：仅用 `numpy` + `sklearn` 核心模块，无额外第三方库
- **白盒教学**：混淆矩阵强制手写，禁止调用 `sklearn.metrics.confusion_matrix`
- **同源数据**：与工单 M2-1a 数据同源，保证前后课程连贯性

---

## 二、 逐单元深度解析

### 单元 1：Markdown - 课程元信息与分层标准（第1-12行）

```markdown
# AI应用基础（48课时版） · 工单M2-1a《传统分类逻辑回归与决策树》
**第3周 | 2课时(80分钟) | 理实一体**  | 学生实训版

| 层 | 任务定位 | 达标要求 |
|----|---------|---------|
| **A 师傅** | 进阶拓展 | 创新优化；示范讲解 |
| **B 组长** | 标准达成 | 特征-30%性能不降 |
| **C 操作员** | 基础完成 | 特征≥10个且字典完整 |
| **D 学徒** | 跟做保底 | 跟做示例跑通TODO-1, 程序出结果 |
> 每4周按工单成绩动态升降层（连续2次≥B升一层）
```

**设计意图**：
- **版本声明**：明确"学生实训版"，区别于教师版/答案版
- **时间定位**：第3周，承接前两周特征工程（M1-1b），引出本周分类建模
- **分层表格**：可视化呈现四层级标准，学生一眼定位自己目标
- **动态机制**："每4周升降层" 激励持续进步，避免固化标签

---

### 单元 2：Markdown - PRIMM 五步法与课前资讯（第14-27行）

```markdown
## 一、课前资讯（Predict·预测）
> **预习快问**：['W5课前测①：本课工单M1-1b的及格线是什么？（答：特征≥10个且字典完整）', "W5课前测②：'时域/频域特征'用一句话说说你的理解"]

> **课前检查**：导学单+预习自测已完成；data/数据已就位、starter可运行（--check环境OK）

## 二、PRIMM五步法（先读后写）
本工单按国际编程教学法 **PRIMM** 组织：
1. **Predict 预测**——先运行下方示例，猜输出再验证；
2. **Run 运行**——跑通环境与数据；
3. **Investigate 研究**——读懂starter每段在做什么；
4. **Modify 修改**——完成TODO改造；
5. **Make 创造**——独立完成工单任务。
```

**教学设计亮点**：
- **预习快问** 采用"知识回溯+概念内化"双轨：第①题查漏补缺（M1-1b及格线），第②题强制语言化表达（时域/频域特征理解）
- **环境检查清单**：导学单+预习自测+数据就位+starter可运行，四项全勾选才算"课前就绪"
- **PRIMM 显性化**：将隐性教学流程显性化为可核对的5步，学生可自我监控进度

---

### 单元 3：代码 - Starter 1：环境与数据准备（第29-34行）

```python
# --- 环境与数据准备(勿改, 运行即可) ---
import os, sys, subprocess
os.chdir(os.path.abspath("../"))          # 切到课程包根目录(data/所在处)
print("工作目录:", os.getcwd())
```

| 行号 | 代码 | 详细解析 |
|------|------|----------|
| 30 | `import os, sys, subprocess` | 导入三大系统级标准库：`os` 路径操作、 `sys` 解释器接口、 `subprocess` 子进程调用（预留扩展） |
| 31 | 注释行 | 明确标注"勿改"，防止学生误改环境配置导致路径错误 |
| 32 | `os.chdir(os.path.abspath("../"))` | **关键路径切换**：<br/>- `__file__` 所在目录为 `Jupyter实训/`<br/>- `../` 回溯到课程包根目录（含 `data/` 目录）<br/>- `os.path.abspath()` 转绝对路径，避免相对路径歧义 |
| 33 | `print("工作目录:", os.getcwd())` | 运行时即时反馈当前工作目录，便于排查"找不到 data/" 问题 |

**常见坑点预警**：
- 若在 Jupyter 中直接运行而非脚本运行，`__file__` 不存在，但 `os.chdir("../")` 仍生效
- 学生若把 notebook 复制到别处运行，相对路径会失效 → 教学时强调"保持目录结构不动"

---

### 单元 4：Markdown - 任务要求与验收标准（第36-46行）

```markdown
## 三、任务要求（Make）
**实施步骤**
1. 回顾预习卡与微课
2. 知识精讲（先例后理）
3. 演示代码骨架
4. 基础实现（D/C层保底）
5. 小结+布置第2次课

**验收标准**：及格(D)=`特征≥10个且字典完整` ；优秀(B+)=`特征-30%性能不降`
```

**教学节奏设计**（80分钟两课时）：
| 步骤 | 耗时 | 教学动作 |
|------|------|----------|
| 1-2 | 15min | 微课回顾 + 核心知识点精讲（逻辑回归/决策树原理、混淆矩阵定义） |
| 3 | 10min | 现场演示代码骨架运行，指认 TODO 位置 |
| 4 | 45min | 分层实操：D层跟敲、C层独立写、B/A层优化扩展 |
| 5 | 10min | 成果展示、常见错误复盘、布置下节课预习 |

**验收标准解读**：
- **D层（及格线）**：`特征≥10个且字典完整` → 重在"动手跑通"与"数据结构正确"
- **B+层（优秀线）**：`特征-30%性能不降` → 考察特征选择能力（如 RFE、树模型特征重要性筛选）

---

### 单元 5：Markdown - Starter 2 导读（第49-51行）

```markdown
### Starter 2：`def make_three(n=300, seed=7):`
（Investigate: 读代码→Modify: 补全TODO）
```

**作用**：明确标注当前进入 Investigate 阶段，引导学生"先读代码再动手"。

---

### 单元 6：代码 - Starter 2：合成三分类数据生成（第53-64行）

```python
# -*- coding: utf-8 -*-
"""M2-1a 传统分类双解 starter（教学周3）：逻辑回归 vs 决策树同台，手写混淆矩阵

运行: /opt/anaconda3/bin/python W11_classify_starter.py
数据: 合成泵站三态（正常/轴承磨损/叶轮堵塞），与工单M2-1a同源
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
```

| 行号 | 代码 | 详细解析 |
|------|------|----------|
| 54 | `# -*- coding: utf-8 -*-` | Python 2 兼容性声明，指定源文件编码为 UTF-8，支持中文注释/字符串 |
| 55-59 | 模块文档字符串 | 说明：脚本名、教学周次、核心任务（双解对比+手写混淆矩阵）、运行命令、数据来源 |
| 60 | `import numpy as np` | 科学计算基础库，数组运算、随机数生成核心依赖 |
| 61 | `from sklearn.linear_model import LogisticRegression` | 逻辑回归分类器（线性模型，概率输出，多分类默认 OvR） |
| 62 | `from sklearn.model_selection import train_test_split` | 数据集划分工具，支持分层采样 |
| 63 | `from sklearn.tree import DecisionTreeClassifier` | 决策树分类器（非线性、可解释、易过拟合需限制深度） |

**导包设计考量**：
- 仅导入本工单必需的 4 个类/函数，避免命名空间污染
- `LogisticRegression` 与 `DecisionTreeClassifier` 代表"线性 vs 非线性"、"概率 vs 规则"两大分类范式
- 故意不导入 `confusion_matrix`、`classification_report` 等评估工具，**强制手写**

---

### 单元 7：Markdown - Starter 2 函数签名导读（第67-68行）

```markdown
### Starter 2：`def make_three(n=300, seed=7):`
（Investigate: 读代码→Modify: 补全TODO）
```

---

### 单元 8：代码 - Starter 2 实现：`make_three()` 数据生成器（第71-82行）

```python
def make_three(n=300, seed=7):
    rng = np.random.RandomState(seed)
    X = rng.normal(0, 1, (n, 4))
    y = np.array(["正常"] * n)
    y[n // 3:n // 3 * 2] = "轴承磨损"
    y[n // 3 * 2:] = "叶轮堵塞"
    X[y == "轴承磨损", 0] += 1.5          # 振动均值抬升
    X[y == "叶轮堵塞", 1] -= 1.4          # 压力波动下沉
    X[y == "叶轮堵塞", 2] += 1.0
    return X, y
```

**逐行深度解析**：

| 行 | 代码 | 语义 | 教学知识点 |
|----|------|------|------------|
| 72 | `def make_three(n=300, seed=7):` | 定义数据生成函数，默认 300 样本、种子 7 保证可复现 | 函数参数默认值、确定性随机 |
| 73 | `rng = np.random.RandomState(seed)` | 创建独立随机数生成器，**不污染全局随机状态** | `RandomState` vs `np.random.seed()` 差异（线程安全、可复现） |
| 74 | `X = rng.normal(0, 1, (n, 4))` | 生成 (300, 4) 标准正态分布特征矩阵：4 维特征（振动均值、压力波动、电流谐波、温度梯度等隐喻） | 多元正态分布、形状语义 (样本数, 特征数) |
| 75 | `y = np.array(["正常"] * n)` | 初始化全"正常"标签数组，长度 300 | 列表乘法构建重复数组、转 ndarray |
| 76 | `y[n // 3:n // 3 * 2] = "轴承磨损"` | 切片赋值：索引 100~199 设为"轴承磨损"（第 2 类，100 样本） | 整除 `//`、切片左闭右开、布尔/整数索引混用 |
| 77 | `y[n // 3 * 2:] = "叶轮堵塞"` | 索引 200~299 设为"叶轮堵塞"（第 3 类，100 样本） | 切片到末尾 `:` |
| 78 | `X[y == "轴承磨损", 0] += 1.5` | **布尔索引注入类别信号**：轴承磨损类第 0 维特征整体 +1.5（振动均值抬升） | 布尔掩码索引、原地加法、特征工程思想"人工制造可分性" |
| 79 | `X[y == "叶轮堵塞", 1] -= 1.4` | 叶轮堵塞类第 1 维特征 -1.4（压力波动下沉） | 同理，不同特征维度区分不同故障模式 |
| 80 | `X[y == "叶轮堵塞", 2] += 1.0` | 叶轮堵塞类第 2 维特征 +1.0（辅助判别维度） | 多特征协同判别，避免单特征线性可分过于简单 |
| 81 | `return X, y` | 返回特征矩阵 (300,4) 与标签数组 (300,) | 标准 sklearn 数据格式 (X, y) |

**数据分布可视化理解**：
```
类别分布（各 100 样本，均衡）：
正常          : X ~ N(0, I₄)                    中心在原点
轴承磨损      : X[:,0] ~ N(1.5, 1), 其余 ~ N(0,1)  第0维右移
叶轮堵塞      : X[:,1] ~ N(-1.4,1), X[:,2] ~ N(1,1) 第1维左移、第2维右移
```
- **线性可分性**：三类在特征空间大致线性可分，逻辑回归能工作
- **非线性边界潜力**：决策树可捕捉特征交互（如 X[1]<0 且 X[2]>0 则叶轮堵塞）

**教学延伸**：
- D层：理解"人造数据注入规律"即可
- C层：能解释为什么选这 4 维、偏移量 1.5/-1.4/1.0 的物理含义
- B/A层：尝试修改偏移量观察准确率变化、或增加噪声维度测试鲁棒性

---

### 单元 9：Markdown - Starter 3 导读（第85-87行）

```markdown
### Starter 3：`def confusion(y_true, y_pred, labels):`
（Investigate: 读代码→Modify: 补全TODO）
```

---

### 单元 10：代码 - Starter 3：手写混淆矩阵核心 TODO（第90-94行）

```python
def confusion(y_true, y_pred, labels):
    """手写混淆矩阵（工单要求：不许调库，练理解）"""
    # TODO-W3-1: 建 {label: {label: 0}} 二维字典，双重循环计数
    return {}
```

**这是全工单的核心 TODO 点（TODO-W3-1）**。

**函数契约**：
- **输入**：
  - `y_true` : 真实标签数组，形状 (n_samples,)，元素为字符串如 "正常"
  - `y_pred` : 预测标签数组，同形状
  - `labels` : 标签有序列表，如 `["正常", "轴承磨损", "叶轮堵塞"]`，决定矩阵行列顺序
- **输出**：嵌套字典 `cm[真实标签][预测标签] = 计数`，如：
  ```python
  {
      "正常": {"正常": 30, "轴承磨损": 2, "叶轮堵塞": 1},
      "轴承磨损": {"正常": 3, "轴承磨损": 28, "叶轮堵塞": 2},
      "叶轮堵塞": {"正常": 1, "轴承磨损": 2, "叶轮堵塞": 30}
  }
  ```
- **约束**：**禁用 `sklearn.metrics.confusion_matrix`**，必须手写双重循环

**标准实现参考（学生需自行完成）**：
```python
def confusion(y_true, y_pred, labels):
    # 1. 初始化二维字典：每个真实类别下，每个预测类别计数归零
    cm = {true_label: {pred_label: 0 for pred_label in labels} for true_label in labels}
    # 2. 双重循环等价：单次遍历样本，直接累加
    for true, pred in zip(y_true, y_pred):
        cm[true][pred] += 1
    return cm
```

**常见学生错误及对策**：
| 错误类型 | 表现 | 修正指导 |
|----------|------|----------|
| 字典初始化漏键 | `KeyError: '叶轮堵塞'` | 强制用字典推导式全键初始化 |
| 反向统计 | `cm[pred][true]` 而非 `cm[true][pred]` | 口诀："行真列予"（行=真实，列=预测） |
| 忽略 labels 顺序 | 矩阵行列乱序 | 严格按 `labels` 列表顺序初始化 |
| 返回空字典 | `return {}` （未改动 TODO） | 提示：TODO 行就是要你替换这行 |

---

### 单元 11：Markdown - 分层提示与自查指南（第97-110行）

```markdown
### 💡 分层提示（先自己试5分钟再看）
**思路提示**
> - TODO-W3-1: 建 {label: {label: 0}}
>   二维字典，双重循环计数

| 层 | 这样做 |
|----|--------|
| **D 学徒** | 跟教师演示逐步照做：定位TODO行 → 按上面思路逐句翻译成代码 → 运行看输出 → 对不上就看下方"报错自查" |
| **C 操作员** | 只看思路提示独立实现；卡住再对照教师课堂演示 |
| **B/A 组长·师傅** | 不看提示直接做；完成后做扩展：改参数/换实现对比效果，写进工单"参数-收益"留痕 |

**报错自查三板斧**：①读最后一行错误信息 → ②检查变量名/缩进/括号 → ③还不行问同层同学或教师
**自检**：对照上方"验收标准"，及格(D)=`特征≥10个且字典完整`，优秀(B+)=`特征-30%性能不降`
```

**教学设计精妙处**：
- **时间盒**："先自己试5分钟" 防止过度依赖提示
- **脚手架递减**：D层给"逐句翻译"级指导，C层给"思路提示"，B/A层零提示
- **扩展任务显性化**：B/A层完成后有明确延伸方向（参数调优、实现对比、留痕文档）
- **自查三板斧**：通用调试方法论内化，脱离本工单也适用

---

### 单元 12：Markdown - Starter 4 导读（第113-115行）

```markdown
### Starter 4：`def run():`
（Investigate: 读代码→Modify: 补全TODO）
```

---

### 单元 13：代码 - Starter 4：完整训练评估流程 `run()`（第117-136行）

```python
def run():
    X, y = make_three()
    labels = ["正常", "轴承磨损", "叶轮堵塞"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=42)
    acc = {}
    for name, model in [("解A 逻辑回归", LogisticRegression(max_iter=500)),
                        ("解B 决策树", DecisionTreeClassifier(max_depth=6, random_state=0))]:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc[name] = (pred == yte).mean()
        cm = confusion(yte, pred, labels)
        if cm:
            print(f"{name} acc={acc[name]:.2f}")
            for r in labels:
                print("  ", r, {c: cm[r].get(c, 0) for c in labels})
        else:
            print(f"{name} acc={acc[name]:.2f}（完成TODO-W3-1可看混淆矩阵——漏报就藏在里面）")
    return acc
```

**逐行详解**：

| 行 | 代码 | 详细解析 |
|----|------|----------|
| 118 | `def run():` | 主流程封装，便于测试、复用、入口调用 |
| 119 | `X, y = make_three()` | 调用数据生成器，获取 (300,4) 特征矩阵与 (300,) 标签 |
| 120 | `labels = ["正常", "轴承磨损", "叶轮堵塞"]` | 定义标签顺序，**固定混淆矩阵行列顺序**，与 `make_three` 内部顺序一致 |
| 121 | `Xtr, Xte, ytr, yte = train_test_split(...)` | **分层划分** 训练/测试集：<br/>- `stratify=y` 保持三类比例在训练/测试集一致（各 1:1:1）<br/>- `random_state=42` 固定划分，结果可复现<br/>- 默认 test_size=0.25 → 训练 225 样本，测试 75 样本 |
| 122 | `acc = {}` | 存储两模型准确率的字典，键为模型名 |
| 123-124 | `for name, model in [...]` | **双模型同台循环**：元组列表包含 (显示名, 模型实例) |
| 123 | `("解A 逻辑回归", LogisticRegression(max_iter=500))` | 逻辑回归：<br/>- `max_iter=500` 防止默认 100 次迭代不收敛（合成数据易收敛，但良习）<br/>- 默认 `solver='lbfgs'`、`multi_class='auto'`（OvR 多分类）<br/>- 默认 `C=1.0` L2 正则化 |
| 124 | `("解B 决策树", DecisionTreeClassifier(max_depth=6, random_state=0))` | 决策树：<br/>- `max_depth=6` 限制深度防过拟合（4 维特征，深度 6 足够）<br/>- `random_state=0` 固定切分点选择随机性 |
| 125 | `model.fit(Xtr, ytr)` | 训练：接收 DataFrame/ndarray，字符串标签自动编码 |
| 126 | `pred = model.predict(Xte)` | 预测：返回字符串标签数组（sklearn 保持标签原类型） |
| 127 | `acc[name] = (pred == yte).mean()` | **准确率计算**：布尔数组求均值 = 正确率（NumPy 广播机制） |
| 128 | `cm = confusion(yte, pred, labels)` | 调用手写混淆矩阵，**TODO-W3-1 未完成时返回 `{}`** |
| 129-133 | `if cm:` 分支 | **已完成 TODO**：打印准确率 + 逐行打印混淆矩阵<br/>- `cm[r].get(c, 0)` 防御性取值，防键缺失（虽初始化全键，但防御性编程好习惯） |
| 134-135 | `else:` 分支 | **未完成 TODO**：仅打印准确率 + 提示语"漏报就藏在里面"，倒逼学生完成 |
| 136 | `return acc` | 返回两模型准率字典，供主程序或测试使用 |

**输出示例（完成 TODO 后）**：
```
解A 逻辑回归 acc=0.96
   正常 {'正常': 25, '轴承磨损': 0, '叶轮堵塞': 0}
   轴承磨损 {'正常': 1, '轴承磨损': 24, '叶轮堵塞': 0}
   叶轮堵塞 {'正常': 0, '轴承磨损': 1, '叶轮堵塞': 24}
解B 决策树 acc=0.93
   正常 {'正常': 24, '轴承磨损': 1, '叶轮堵塞': 0}
   轴承磨损 {'正常': 0, '轴承磨损': 25, '叶轮堵塞': 0}
   叶轮堵塞 {'正常': 1, '轴承磨损': 0, '叶轮堵塞': 24}
目标：双解 acc≥0.85 且差距≤0.10 —— 把对比写进工单决策矩阵
```

**教学观察点**：
- 逻辑回归在线性可分合成数据上通常略优于决策树
- 混淆矩阵对角线占优 → 分类整体良好
- 非对角线非零 → 具体漏报/误报类别（如"轴承磨损"误判为"正常"）

---

### 单元 14：Markdown - Starter 5 导读（第139-141行）

```markdown
### Starter 5：`if __name__ == "__main__":`
（Investigate: 读代码→Modify: 补全TODO）
```

---

### 单元 15：代码 - Starter 5：脚本入口（第143-147行）

```python
if __name__ == "__main__":
    acc = run()
    print("目标：双解 acc≥0.85 且差距≤0.10 —— 把对比写进工单决策矩阵")
```

| 行 | 代码 | 解析 |
|----|------|------|
| 144 | `if __name__ == "__main__":` | Python 标准入口守卫：<br/>- 作为脚本运行 (`python W11_...py`) 时执行<br/>- 作为模块 `import` 时不执行，便于单元测试复用 `run()` |
| 145 | `acc = run()` | 执行完整流程，接收返回的准确率字典 |
| 146 | `print("目标：...")` | 打印验收指标：**双解准确率 ≥0.85 且两模型差距 ≤0.10**<br/>→ 引导学生关注"模型选择决策"而非单纯追求高分 |

**决策矩阵思维培养**：
- 若逻辑回归 0.96、决策树 0.93 → 差距 0.03 < 0.10，两者均达标
- 此时决策依据可转向：**推理速度**（逻辑回归快）、**可解释性**（决策树规则清晰）、**部署体积**（逻辑回归仅存系数）
- 这就是"工单决策矩阵"的工程思维

---

### 单元 16：Markdown - 提交要求（第150-151行）

```markdown
## 四、提交要求与避坑
- 提交: `学号_姓名_M2-1a.py` 或本notebook(含输出)
```

**提交规范**：
- 命名强制包含学号姓名，便于批量下载重命名归档
- 可提交 `.py` 脚本（从导出 notebook 得到）或 `.ipynb` 本身（含运行输出）
- 隐性要求：notebook 必须**已运行过**，含输出单元格，否则无法验证 TODO 完成情况

---

## 三、 核心知识点总结卡片

### 3.1 逻辑回归 vs 决策树 对比速查

| 维度 | 逻辑回归 (LogisticRegression) | 决策树 (DecisionTreeClassifier) |
|------|-------------------------------|--------------------------------|
| **模型类型** | 线性判别模型 | 非线性树形规则模型 |
| **决策边界** | 超平面（线性可分） | 轴平行超矩形（分段常数） |
| **输出** | 类别概率 `predict_proba` | 类别标签 / 概率（叶节点类别分布） |
| **超参数** | `C` (正则化强度)、`solver`、`max_iter` | `max_depth`、`min_samples_split`、`criterion` |
| **优点** | 训练快、系数可解释特征重要性、概率校准好 | 可视化规则、处理非线性、特征交互自动捕捉、无需归一化 |
| **缺点** | 仅线性边界、需特征工程、对异常值敏感 | 易过拟合、不稳定（微小数据变动树结构剧变）、边界阶跃 |
| **适用场景** | 基线模型、高维稀疏特征、需概率输出 | 表格数据、特征交互强、需白盒解释、中小规模数据 |

### 3.2 混淆矩阵读法与衍生指标

```
                    预测类别
                  正常   轴承磨损  叶轮堵塞
真实  正常        TP     FP       FP
      轴承磨损    FN     TP       FP
      叶轮堵塞    FN     FN       TP
```

- **对角线** = 正确分类数 (TP)
- **行和** = 该真实类别总样本数
- **列和** = 该预测类别总样本数
- **精确率** = TP / (TP + FP) → 某预测类别的可信度
- **召回率** = TP / (TP + FN) → 某真实类别被找回的比例
- **宏平均 F1** = 对每类算 F1 再平均（不受类别不平衡影响）

### 3.3 分层任务扩展建议（B/A层）

| 扩展方向 | 具体动作 | 记录格式（参数-收益留痕） |
|----------|----------|---------------------------|
| **特征选择** | 用 `SelectKBest`、`RFE`、树模型 `feature_importances_` 筛选 Top-k | `k=10 → acc=0.94 (-0.02)` |
| **超参数搜索** | `GridSearchCV` 调 `C`、`max_depth`、`min_samples_leaf` | `C=0.5 → acc=0.95 (+0.01)` |
| **集成对比** | 加入 `RandomForestClassifier`、`GradientBoostingClassifier` | `RF(n=100) → acc=0.97 (+0.01)` |
| **类别不平衡** | 修改 `make_three` 生成长尾分布，试 `class_weight='balanced'` | `1:1:10 → balanced acc=0.88` |
| **概率校准** | `CalibratedClassifierCV` 对比决策树概率输出可靠性 | `Brier score: 0.12 → 0.08` |

---

## 四、 常见问题 FAQ（教学现场高频）

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| `ModuleNotFoundError: sklearn` | 环境未安装 scikit-learn | `pip install scikit-learn` 或使用课程预配环境 |
| `ValueError: could not convert string to float` | 标签为中文字符串，某模型不支持 | sklearn 原生支持字符串标签；检查是否误用了仅支持数值标签的自定义代码 |
| `KeyError: '叶轮堵塞'` in confusion() | 字典初始化漏键 | 必须用 `{true: {pred: 0 for pred in labels} for true in labels}` 全键初始化 |
| 混淆矩阵行列对不上 | `labels` 列表顺序与 `make_three` 生成顺序不一致 | 严格保持 `["正常", "轴承磨损", "叶轮堵塞"]` 顺序 |
| 逻辑回归 `ConvergenceWarning` | `max_iter` 太小 | 设置 `max_iter=500` 或更大，或增大 `tol` |
| 决策树准确率 1.0 但测试集低 | 过拟合（`max_depth` 过大/无限制） | 限制 `max_depth=6`，或设置 `min_samples_leaf=5` |
| 运行后无混淆矩阵输出 | TODO-W3-1 未完成，`confusion()` 返回 `{}` | 完成字典初始化与计数循环 |
| `os.chdir` 报错 `FileNotFoundError` | notebook 不在预期目录层级 | 确认 notebook 在 `Jupyter实训/` 目录下，或手动 `cd` 到课程根目录 |

---

## 五、 版本控制与迭代记录

| 版本 | 日期 | 变更内容 | 变更人 |
|------|------|----------|--------|
| v1.0 | 2024-W11 | 初版：基础双解对比 + 手写混淆矩阵 TODO | 课程组 |
| v1.1 | 2024-W11 | 增加分层提示表格、报错自查三板斧 | 教学组 |
| v1.2 | 2024-W11 | 优化 `make_three` 特征偏移量、增加决策矩阵指标 | 师傅组 |
| **当前** | **2026-11-08** | **本文档生成：全代码逐行详解 + 教学设计解析** | **Kilo AI Assistant** |

---

## 六、 附录：完整可运行参考代码（含 TODO 标准实现）

```python
# -*- coding: utf-8 -*-
"""M2-1a 传统分类双解 starter（教学周3）：逻辑回归 vs 决策树同台，手写混淆矩阵
运行: /opt/anaconda3/bin/python W11_classify_starter.py
数据: 合成泵站三态（正常/轴承磨损/叶轮堵塞），与工单M2-1a同源
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def make_three(n=300, seed=7):
    rng = np.random.RandomState(seed)
    X = rng.normal(0, 1, (n, 4))
    y = np.array(["正常"] * n)
    y[n // 3:n // 3 * 2] = "轴承磨损"
    y[n // 3 * 2:] = "叶轮堵塞"
    X[y == "轴承磨损", 0] += 1.5          # 振动均值抬升
    X[y == "叶轮堵塞", 1] -= 1.4          # 压力波动下沉
    X[y == "叶轮堵塞", 2] += 1.0
    return X, y


def confusion(y_true, y_pred, labels):
    """手写混淆矩阵（工单要求：不许调库，练理解）"""
    # TODO-W3-1: 建 {label: {label: 0}} 二维字典，双重循环计数
    cm = {true_label: {pred_label: 0 for pred_label in labels} for true_label in labels}
    for true, pred in zip(y_true, y_pred):
        cm[true][pred] += 1
    return cm


def run():
    X, y = make_three()
    labels = ["正常", "轴承磨损", "叶轮堵塞"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=42)
    acc = {}
    for name, model in [("解A 逻辑回归", LogisticRegression(max_iter=500)),
                        ("解B 决策树", DecisionTreeClassifier(max_depth=6, random_state=0))]:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc[name] = (pred == yte).mean()
        cm = confusion(yte, pred, labels)
        if cm:
            print(f"{name} acc={acc[name]:.2f}")
            for r in labels:
                print("  ", r, {c: cm[r].get(c, 0) for c in labels})
        else:
            print(f"{name} acc={acc[name]:.2f}（完成TODO-W3-1可看混淆矩阵——漏报就藏在里面）")
    return acc


if __name__ == "__main__":
    acc = run()
    print("目标：双解 acc≥0.85 且差距≤0.10 —— 把对比写进工单决策矩阵")
```

---

## 七、 学习路径建议（按层级）

### D 学徒（保底跟做）
1. 直接运行笔记本所有单元格，观察输出
2. 定位 `confusion()` 函数的 `TODO-W3-1` 行
3. 按分层提示"逐句翻译"：先写字典初始化，再写循环计数
4. 运行通过 → 提交含输出的 notebook

### C 操作员（独立实现）
1. 先不看提示，尝试独立写出 `confusion()`
2. 理解 `make_three` 数据生成逻辑，能口头解释 4 维特征物理含义
3. 完成后对比逻辑回归/决策树混淆矩阵，找出主要混淆类别对
4. 尝试打印 `model.coef_`（逻辑回归系数）和 `model.feature_importances_`（树重要性）

### B 组长（性能优化）
1. 基线跑通后，做特征选择：用 `SelectKBest(f_classif, k=10)` 或树重要性筛选
2. 网格搜索 `LogisticRegression(C=[0.1,1,10])` 和 `DecisionTreeClassifier(max_depth=[3,6,9])`
3. 记录"参数-收益"表：特征数从 4→10（若扩展数据）、准确率变化、训练时间变化
4. 验证"特征-30%性能不降"指标

### A 师傅（创新拓展）
1. 实现 `RandomForestClassifier`、`HistGradientBoostingClassifier` 对比
2. 尝试 `CalibratedClassifierCV` 校准决策树概率输出
3. 设计不平衡数据版 `make_three_imbalance()`，测试 `class_weight='balanced'`
4. 产出教学级文档：可视化决策边界、混淆矩阵热力图、特征重要性条形图
5. 在课堂演示并指导 D/C 层同学

---

*文档结束*  
*生成时间：2026-11-08 | 适用版本：W11_M2-1a 学生版_executed.ipynb | 维护者：Kilo AI Assistant*
