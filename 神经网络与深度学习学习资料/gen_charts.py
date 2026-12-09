# -*- coding: utf-8 -*-
"""生成学习资料全部图表 -> assets/*.png（部分图表使用真实训练产物）"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np
import json

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "STHeiti"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

C = {"blue": "#2563EB", "cyan": "#0891B2", "green": "#059669", "orange": "#EA580C",
     "purple": "#7C3AED", "red": "#DC2626", "gray": "#6B7280", "yellow": "#CA8A04"}

def box(ax, x, y, w, h, text, color, fs=11, tc="white", alpha=0.93):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", fc=color, ec="none", alpha=alpha))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")

def arrow(ax, x1, y1, x2, y2, color=None, lw=2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color or C["gray"]))

# ============ 图1: 生物神经元 vs 人工神经元 ============
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
ax.add_patch(Circle((3, 2.5), 0.75, fc=C["purple"], alpha=0.9))
ax.text(3, 2.5, "细胞体", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
for dy in (-0.9, -0.3, 0.3, 0.9):
    ax.plot([0.6, 2.35], [2.5 + dy*1.4, 2.5 + dy*0.5], color=C["purple"], lw=2.5)
ax.text(0.7, 4.15, "树突\n(接收信号)", fontsize=10.5, color=C["purple"], ha="center")
ax.plot([3.75, 6.2], [2.5, 2.5], color=C["purple"], lw=3.5)
ax.text(5.0, 2.85, "轴突(传出信号)", fontsize=10.5, color=C["purple"], ha="center")
for dy in (-0.5, 0, 0.5):
    ax.plot([6.2, 7.0], [2.5, 2.5 + dy], color=C["purple"], lw=2.5)
ax.text(7.1, 2.5, "突触\n(连接下一个)", fontsize=10.5, color=C["purple"], ha="left", va="center")
ax.set_xlim(0, 9); ax.set_ylim(0.5, 4.8); ax.axis("off")
ax.set_title("生物神经元", fontsize=13, fontweight="bold")

ax = axes[1]
for i, (lab, dy) in enumerate([("x₁", 1.2), ("x₂", 0), ("x₃", -1.2)]):
    ax.add_patch(Circle((1, 2.5 + dy), 0.32, fc=C["blue"], alpha=0.9))
    ax.text(1, 2.5 + dy, lab, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.plot([1.32, 3.1], [2.5 + dy, 2.5], color=C["gray"], lw=1.8)
    ax.text(2.1, 2.5 + dy*0.55 + 0.18, f"w{i+1}", fontsize=10, color=C["red"])
ax.add_patch(Circle((3.5, 2.5), 0.5, fc=C["orange"], alpha=0.95))
ax.text(3.5, 2.5, "Σ+b", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
arrow(ax, 4.0, 2.5, 4.9, 2.5)
box(ax, 4.9, 2.1, 1.3, 0.8, "激活\nf", C["green"], fs=11)
arrow(ax, 6.2, 2.5, 7.1, 2.5)
ax.add_patch(Circle((7.5, 2.5), 0.35, fc=C["red"], alpha=0.9))
ax.text(7.5, 2.5, "y", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
ax.text(1, 4.15, "输入(特征)", fontsize=10.5, color=C["blue"], ha="center")
ax.text(3.5, 3.35, "加权求和", fontsize=10.5, color=C["orange"], ha="center")
ax.text(7.5, 3.35, "输出", fontsize=10.5, color=C["red"], ha="center")
ax.set_xlim(0, 9); ax.set_ylim(0.5, 4.8); ax.axis("off")
ax.set_title("人工神经元（数学模型）", fontsize=13, fontweight="bold")
fig.suptitle("图1  从生物神经元到人工神经元：一次巧妙的数学抽象", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_neuron.png", bbox_inches="tight"); plt.close(fig)

# ============ 图2: 感知机结构（AND门实例） ============
fig, ax = plt.subplots(figsize=(9.5, 4.4))
for lab, dy, val in [("x₁", 0.9, "0或1"), ("x₂", -0.9, "0或1")]:
    ax.add_patch(Circle((1.2, 2.2 + dy), 0.4, fc=C["blue"], alpha=0.9))
    ax.text(1.2, 2.2 + dy, lab, ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(1.2, 2.2 + dy - 0.62, val, ha="center", fontsize=9.5, color=C["gray"])
    ax.plot([1.6, 3.6], [2.2 + dy, 2.2], color=C["gray"], lw=2)
ax.text(2.5, 3.0, "w₁=1", fontsize=11, color=C["red"], fontweight="bold")
ax.text(2.5, 1.35, "w₂=1", fontsize=11, color=C["red"], fontweight="bold")
ax.add_patch(Circle((4.1, 2.2), 0.55, fc=C["orange"], alpha=0.95))
ax.text(4.1, 2.2, "Σ", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
ax.text(4.1, 1.35, "b = -1.5", fontsize=11, color=C["purple"], ha="center", fontweight="bold")
arrow(ax, 4.65, 2.2, 5.6, 2.2)
ax.text(5.1, 2.5, "z", fontsize=11, color=C["gray"])
box(ax, 5.6, 1.75, 1.6, 0.9, "阶跃函数\nz≥0→1", C["green"], fs=10.5)
arrow(ax, 7.2, 2.2, 8.1, 2.2)
ax.add_patch(Circle((8.55, 2.2), 0.4, fc=C["red"], alpha=0.9))
ax.text(8.55, 2.2, "y", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
ax.text(5, 3.6, "y = f(w₁x₁ + w₂x₂ + b)：只有 x₁=x₂=1 时 z=0.5≥0，输出 1",
        ha="center", fontsize=11.5, color="#111827", fontweight="bold")
ax.set_xlim(0.3, 9.5); ax.set_ylim(0.6, 4.1); ax.axis("off")
ax.set_title("图2  感知机实现 AND 门（对应案例1的真实参数）", fontsize=15, fontweight="bold", pad=10)
fig.tight_layout()
fig.savefig("assets/chart_perceptron.png", bbox_inches="tight"); plt.close(fig)

# ============ 图3: 激活函数曲线 ============
fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
x = np.linspace(-5, 5, 400)
funcs = [("Sigmoid：压缩到(0,1)", 1/(1+np.exp(-x)), C["blue"], "输出像概率；深层网络易梯度消失"),
         ("Tanh：压缩到(-1,1)", np.tanh(x), C["green"], "零中心化；同样有梯度消失问题"),
         ("ReLU：负数归零", np.maximum(0, x), C["red"], "计算快、缓解梯度消失，深度学习默认首选"),
         ("Leaky ReLU：负数留小斜率", np.where(x > 0, x, 0.1*x), C["purple"], "避免ReLU神经元'死亡'")]
for ax, (t, yv, c, note) in zip(axes.flat, funcs):
    ax.plot(x, yv, lw=2.8, color=c)
    ax.axhline(0, color="gray", lw=0.8); ax.axvline(0, color="gray", lw=0.8)
    ax.grid(alpha=0.3)
    ax.set_title(t, fontsize=12, fontweight="bold")
    ax.text(0.03, 0.95, note, transform=ax.transAxes, fontsize=9, va="top", color=C["gray"])
fig.suptitle("图3  四种常用激活函数：给网络注入'非线性'的关键", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_activations.png", bbox_inches="tight"); plt.close(fig)

# ============ 图4: 前向传播数值计算图 ============
fig, ax = plt.subplots(figsize=(11, 4.8))
# 输入
for lab, dy, v in [("x₁", 0.9, "0.5"), ("x₂", -0.9, "0.8")]:
    ax.add_patch(Circle((1, 2.4 + dy), 0.38, fc=C["blue"], alpha=0.9))
    ax.text(1, 2.4 + dy, f"{lab}\n{v}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
# 隐藏层
h_vals = ["z₁=0.39\na₁=0.596", "z₂=0.52\na₂=0.627"]
for dy, t in zip((0.9, -0.9), h_vals):
    ax.add_patch(Circle((4.2, 2.4 + dy), 0.55, fc=C["orange"], alpha=0.92))
    ax.text(4.2, 2.4 + dy, t, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    for sy in (0.9, -0.9):
        ax.plot([1.38, 3.68], [2.4 + sy, 2.4 + dy], color=C["gray"], lw=1.4, alpha=0.7)
# 输出
ax.add_patch(Circle((7.6, 2.4), 0.6, fc=C["red"], alpha=0.92))
ax.text(7.6, 2.4, "z=0.874\ny=0.706", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
for dy in (0.9, -0.9):
    ax.plot([4.75, 7.05], [2.4 + dy, 2.4], color=C["gray"], lw=1.6)
ax.text(1, 4.15, "输入层", ha="center", fontsize=12, fontweight="bold", color=C["blue"])
ax.text(4.2, 4.15, "隐藏层(sigmoid)", ha="center", fontsize=12, fontweight="bold", color=C["orange"])
ax.text(7.6, 4.15, "输出层(sigmoid)", ha="center", fontsize=12, fontweight="bold", color=C["red"])
ax.text(2.6, 0.75, "W₁=[[0.1,0.3],[0.2,0.4]], b₁=0.1", ha="center", fontsize=10, color=C["gray"])
ax.text(6.1, 0.75, "W₂=[0.5,0.6], b₂=0.2", ha="center", fontsize=10, color=C["gray"])
arrow(ax, 8.4, 2.4, 9.6, 2.4, color=C["red"])
ax.text(9.7, 2.4, "预测\n0.706", fontsize=11, color=C["red"], va="center", fontweight="bold")
ax.set_xlim(0.2, 10.8); ax.set_ylim(0.3, 4.7); ax.axis("off")
ax.set_title("图4  前向传播：数值一层层向前流动（与案例3手算结果一致）", fontsize=15, fontweight="bold", pad=10)
fig.tight_layout()
fig.savefig("assets/chart_forward.png", bbox_inches="tight"); plt.close(fig)

# ============ 图5: 梯度下降下山示意 ============
fig, ax = plt.subplots(figsize=(9, 5))
xs = np.linspace(-3, 3, 300)
ys = np.linspace(-3, 3, 300)
XX, YY = np.meshgrid(xs, ys)
ZZ = XX**2 + 2*YY**2 + 0.3*np.sin(3*XX)*np.cos(3*YY)
cs = ax.contourf(XX, YY, ZZ, levels=25, cmap="YlOrRd", alpha=0.85)
fig.colorbar(cs, ax=ax, label="损失 loss（海拔越高损失越大）")
# 梯度下降路径
px, py = 2.4, 2.2
path = [(px, py)]
for _ in range(14):
    gx = 2*px + 0.9*np.cos(3*px)*np.cos(3*py)
    gy = 4*py - 0.9*np.sin(3*px)*np.sin(3*py)
    px -= 0.12*gx; py -= 0.12*gy
    path.append((px, py))
path = np.array(path)
ax.plot(path[:, 0], path[:, 1], "o-", color=C["blue"], lw=2.5, ms=6, label="梯度下降路径")
ax.plot(path[0, 0], path[0, 1], "o", color=C["red"], ms=12, label="起点(随机初始化)")
ax.plot(path[-1, 0], path[-1, 1], "*", color=C["green"], ms=20, label="终点(损失最小)")
ax.legend(fontsize=10, loc="upper left")
ax.set_xlabel("参数 w₁"); ax.set_ylabel("参数 w₂")
ax.set_title("图5  梯度下降 = 蒙眼下山：每步朝最陡的下坡方向走一小步", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_gd.png", bbox_inches="tight"); plt.close(fig)

# ============ 图6: 反向传播链式法则 ============
fig, ax = plt.subplots(figsize=(11, 4.2))
stages = [("输入 x", C["blue"]), ("加权求和\nz=wx+b", C["orange"]), ("激活\na=f(z)", C["green"]),
          ("损失\nL=(a-y)²", C["red"])]
for i, (t, c) in enumerate(stages):
    box(ax, 0.5 + i*2.7, 2.2, 2.2, 1.0, t, c, fs=11.5)
    if i < 3:
        arrow(ax, 0.5 + i*2.7 + 2.25, 2.7, 0.5 + (i+1)*2.7 - 0.05, 2.7, color=C["blue"], lw=2.5)
ax.text(5.9, 3.65, "前向传播：算出预测和损失 →", ha="center", fontsize=12, color=C["blue"], fontweight="bold")
for i, t in enumerate(["∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w", "链式法则：一环扣一环", "梯度回传"]):
    pass
arrow(ax, 8.6, 1.9, 3.2, 1.9, color=C["red"], lw=2.5)
ax.text(5.9, 1.5, "← 反向传播：损失对每个参数的梯度沿原路回传", ha="center", fontsize=12, color=C["red"], fontweight="bold")
box(ax, 2.6, 0.35, 6.6, 0.75, "∂L/∂w = ∂L/∂a × ∂a/∂z × ∂z/∂w   （链式法则）", "#111827", fs=12)
ax.set_xlim(0, 11.6); ax.set_ylim(0, 4.2); ax.axis("off")
ax.set_title("图6  反向传播：用链式法则把'误差责任'分摊到每个参数", fontsize=15, fontweight="bold", pad=10)
fig.tight_layout()
fig.savefig("assets/chart_backprop.png", bbox_inches="tight"); plt.close(fig)

# ============ 图7: 浅层 vs 深层网络 ============
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
def draw_net(ax, layers, title, note):
    n_l = len(layers)
    xs = np.linspace(1, 9, n_l)
    pos = []
    for li, n in enumerate(layers):
        ys = np.linspace(0.6, 4.4, n) if n > 1 else [2.5]
        col = [C["blue"], *([C["orange"]]*(n_l-2)), C["red"]][li]
        for y in ys:
            ax.add_patch(Circle((xs[li], y), 0.22, fc=col, alpha=0.9))
        pos.append([(xs[li], y) for y in ys])
    for li in range(n_l - 1):
        for (x1, y1) in pos[li]:
            for (x2, y2) in pos[li+1]:
                ax.plot([x1, x2], [y1, y2], color=C["gray"], lw=0.6, alpha=0.45)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.text(5, 4.95, note, ha="center", fontsize=10, color=C["gray"])
draw_net(axes[0], [3, 4, 1], "浅层网络（1个隐藏层）", "只能学较简单的边界")
draw_net(axes[1], [3, 6, 6, 4, 1], "深度神经网络（3个隐藏层）", "逐层抽象，能学复杂模式")
fig.suptitle("图7  '深度'的含义：隐藏层更多，特征抽象能力更强", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_depth.png", bbox_inches="tight"); plt.close(fig)

# ============ 图8: 特征层次抽象 ============
fig, ax = plt.subplots(figsize=(11, 3.6))
levels = [("像素", "原始数值\n0~255", C["gray"]), ("边缘/线条", "第1-2层学到\n明暗交界", C["blue"]),
          ("纹理/形状", "中间层学到\n局部组合", C["green"]), ("部件", "更深层学到\n轮子/窗户", C["orange"]),
          ("完整物体", "输出层判断\n汽车/人脸", C["purple"])]
for i, (t, d, c) in enumerate(levels):
    x = 0.4 + i*2.3
    box(ax, x, 1.0, 2.0, 1.9, "", c)
    ax.text(x + 1.0, 2.5, t, ha="center", fontsize=12.5, color="white", fontweight="bold")
    ax.text(x + 1.0, 1.65, d, ha="center", va="center", fontsize=9.5, color="white")
    if i < 4:
        arrow(ax, x + 2.05, 1.95, x + 2.28, 1.95, lw=2.5)
ax.text(6, 3.35, "深度网络自动完成：低级特征 → 高级语义（无需人工设计特征！）",
        ha="center", fontsize=12, color="#111827", fontweight="bold")
ax.set_xlim(0, 12.2); ax.set_ylim(0.5, 3.8); ax.axis("off")
ax.set_title("图8  深度网络的特征层次：以图像识别为例", fontsize=15, fontweight="bold", pad=8)
fig.tight_layout()
fig.savefig("assets/chart_hierarchy.png", bbox_inches="tight"); plt.close(fig)

# ============ 图9: 欠拟合/合适/过拟合（真实数据） ============
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
X, y = make_moons(n_samples=200, noise=0.3, random_state=42)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
configs = [(("欠拟合：网络太小", (1,), C["orange"])),
           (("恰到好处", (8,), C["green"])),
           (("过拟合：网络太大", (256, 256), C["red"]))]
xx, yy = np.meshgrid(np.linspace(-1.8, 2.8, 200), np.linspace(-1.3, 1.8, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
for ax, (t, hidden, c) in zip(axes, configs):
    m = MLPClassifier(hidden_layer_sizes=hidden, max_iter=3000, random_state=42).fit(X, y)
    Z = m.predict_proba(grid)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.6)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=22, linewidths=0.4)
    ax.set_title(f"{t}\n隐藏层={hidden}", fontsize=11.5, fontweight="bold", color=c)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("图9  决策边界对比：欠拟合学不会，过拟合死记硬背（真实训练结果）", fontsize=14.5, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_overfit.png", bbox_inches="tight"); plt.close(fig)

# ============ 图10: XOR 决策边界（真实训练产物） ============
d = np.load("assets/xor_artifacts.npz")
W1, b1, W2, b2, hist = d["W1"], d["b1"], d["W2"], d["b2"], d["history"]
def sigmoid(x): return 1/(1+np.exp(-x))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.plot(range(1, len(hist)+1), hist, lw=2.5, color=C["red"])
ax.set_xlabel("训练轮次 epoch"); ax.set_ylabel("损失 loss")
ax.set_title(f"训练损失：{hist[0]:.3f} → {hist[-1]:.4f}", fontsize=12.5, fontweight="bold")
ax.grid(alpha=0.3)
ax = axes[1]
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
Z = sigmoid(sigmoid(grid @ W1 + b1) @ W2 + b2).reshape(xx.shape)
ax.contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.7)
Xp = np.array([[0,0],[0,1],[1,0],[1,1]]); Yp = np.array([0,1,1,0])
ax.scatter(Xp[:,0], Xp[:,1], c=Yp, cmap="RdBu_r", edgecolors="k", s=130, linewidths=1.2)
for (px, py), lab in zip(Xp, ["0","1","1","0"]):
    ax.annotate(lab, (px, py), textcoords="offset points", xytext=(10, 8), fontsize=12, fontweight="bold")
ax.set_title("训练后的决策边界（4个样本全部分类正确）", fontsize=12.5, fontweight="bold")
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
fig.suptitle("图10  两层网络攻克 XOR：单层感知机无法解决的经典问题（案例4真实结果）", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_xor.png", bbox_inches="tight"); plt.close(fig)

# ============ 图11: PyTorch 训练曲线（真实产物） ============
d = np.load("assets/torch_artifacts.npz")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(d["loss"], lw=2.5, color=C["red"])
ax.set_xlabel("epoch"); ax.set_ylabel("交叉熵损失")
ax.set_title(f"损失下降：{d['loss'][0]:.3f} → {d['loss'][-1]:.3f}", fontsize=12.5, fontweight="bold")
ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(d["acc"]*100, lw=2.5, color=C["green"])
ax.set_xlabel("epoch"); ax.set_ylabel("测试准确率 (%)")
ax.set_ylim(40, 100)
ax.set_title(f"准确率上升：{d['acc'][0]:.1%} → {d['acc'][-1]:.1%}", fontsize=12.5, fontweight="bold")
ax.grid(alpha=0.3)
fig.suptitle("图11  PyTorch 深度网络训练过程（案例7真实运行曲线）", fontsize=14.5, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_training.png", bbox_inches="tight"); plt.close(fig)

# ============ 图12: 手写数字识别样例（真实产物） ============
d = np.load("assets/digits_artifacts.npz")
fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
for ax, img, p, t in zip(axes.flat, d["test_images"], d["test_pred"], d["test_true"]):
    ax.imshow(img, cmap="gray_r")
    ok = p == t
    ax.set_title(f"预测:{p} 真实:{t}", fontsize=11, fontweight="bold",
                 color=C["green"] if ok else C["red"])
    ax.axis("off")
fig.suptitle("图12  手写数字识别实测：8张测试图7张正确（案例6真实结果，第5张'3'误判为'2'）",
             fontsize=13.5, fontweight="bold")
fig.tight_layout()
fig.savefig("assets/chart_digits.png", bbox_inches="tight"); plt.close(fig)

# ============ 图13: CNN 卷积操作示意 ============
fig, ax = plt.subplots(figsize=(11, 4.4))
inp = np.array([[1,2,3,0,1],[0,1,2,3,0],[1,0,1,2,3],[2,3,0,1,2],[3,1,2,0,1]])
ker = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
out = np.zeros((3,3))
for i in range(3):
    for j in range(3):
        out[i,j] = np.sum(inp[i:i+3, j:j+3] * ker)
def draw_grid(x0, y0, mat, title, cmap="Blues"):
    n, m = mat.shape
    vmax = max(np.abs(mat).max(), 1)
    for i in range(n):
        for j in range(m):
            v = mat[i,j]
            color = plt.cm.RdBu_r(0.5 + v/vmax*0.45) if cmap=="div" else plt.cm.Blues(0.15 + (v/vmax)*0.7)
            ax.add_patch(plt.Rectangle((x0+j*0.55, y0-i*0.55), 0.52, 0.52, fc=color, ec="white", lw=1.5))
            if cmap == "div":
                tc = "white" if abs(v)/vmax > 0.4 else "#111827"
            else:
                tc = "white" if v/vmax > 0.5 else "#1E3A8A"
            ax.text(x0+j*0.55+0.26, y0-i*0.55+0.26, f"{v:g}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=tc)
    ax.text(x0+m*0.275, y0+0.62, title, ha="center", fontsize=11.5, fontweight="bold")
draw_grid(0.5, 3.0, inp, "输入图像 5×5")
ax.text(3.6, 1.9, "*", fontsize=26, ha="center", fontweight="bold")
draw_grid(4.0, 2.7, ker, "卷积核 3×3（边缘检测）")
ax.text(6.2, 1.9, "=", fontsize=24, ha="center", fontweight="bold")
draw_grid(6.7, 2.7, out, "特征图 3×3", cmap="div")
ax.text(9.6, 1.9, "→", fontsize=22, ha="center", fontweight="bold")
ax.text(10.0, 1.9, "池化\n全连接\n分类", fontsize=11, va="center", color=C["purple"], fontweight="bold")
ax.text(5.5, 0.35, "卷积核在图像上滑动，逐块做'加权求和'，提取边缘等局部特征", ha="center", fontsize=11, color=C["gray"])
ax.set_xlim(0, 11.5); ax.set_ylim(-0.1, 3.9); ax.axis("off")
ax.set_title("图13  卷积操作：CNN 提取图像特征的基本动作（真实数值计算）", fontsize=15, fontweight="bold", pad=8)
fig.tight_layout()
fig.savefig("assets/chart_cnn.png", bbox_inches="tight"); plt.close(fig)

# ============ 图14: 工业互联网应用场景 ============
fig, ax = plt.subplots(figsize=(11, 4.6))
box(ax, 4.0, 3.3, 4.0, 0.95, "深度神经网络", C["purple"], fs=14)
apps = [("预测性维护", "传感器时序数据\n→ LSTM/Transformer\n提前预警设备故障", C["blue"], 0.4),
        ("缺陷检测", "产品图像\n→ CNN/YOLO\n自动识别表面缺陷", C["green"], 4.0),
        ("能耗优化", "工况数据\n→ 回归网络\n优化工艺参数", C["orange"], 7.6)]
for t, d, c, x in apps:
    box(ax, x, 0.9, 3.4, 1.9, "", c)
    ax.text(x+1.7, 2.4, t, ha="center", fontsize=13, color="white", fontweight="bold")
    ax.text(x+1.7, 1.55, d, ha="center", va="center", fontsize=9.8, color="white")
    arrow(ax, 6.0, 3.25, x+1.7, 2.85, lw=2.2)
ax.text(6.0, 4.65, "本课程后续模块：W6 CNN/LSTM → W7 ResNet迁移 → W8 YOLO缺陷检测",
        ha="center", fontsize=11, color=C["gray"])
ax.set_xlim(0, 11.6); ax.set_ylim(0.4, 5.0); ax.axis("off")
ax.set_title("图14  神经网络在工业互联网中的三大典型应用（本专业方向）", fontsize=15, fontweight="bold", pad=8)
fig.tight_layout()
fig.savefig("assets/chart_industry.png", bbox_inches="tight"); plt.close(fig)

print("charts done: 14")
