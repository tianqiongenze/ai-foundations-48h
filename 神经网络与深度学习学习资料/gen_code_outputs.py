# -*- coding: utf-8 -*-
"""运行学习资料中全部代码案例，捕获真实输出 -> outputs.json + artifacts.json(供图表使用)"""
import io, json, contextlib
import numpy as np

SNIPPETS = {}

SNIPPETS["neuron_and"] = '''
# 案例1：一个神经元学会"与门"（AND）——神经网络的最小单元
import numpy as np

def neuron(x, w, b):
    """一个感知机：加权求和 -> 阶跃激活"""
    z = np.dot(w, x) + b          # 加权求和
    return 1 if z >= 0 else 0     # 阶跃函数：>=0 输出1，否则输出0

w = np.array([1.0, 1.0])   # 两个输入的权重
b = -1.5                   # 偏置（门槛）

print("输入x1 输入x2 | 加权和z | 输出(AND)")
for x1, x2 in [(0,0), (0,1), (1,0), (1,1)]:
    x = np.array([x1, x2])
    z = np.dot(w, x) + b
    print(f"  {x1}      {x2}    |  {z:5.1f}  |   {neuron(x, w, b)}")
print("\\n结论：只有两个输入都为1时输出才为1 —— 一个神经元就实现了AND逻辑！")
'''

SNIPPETS["activation_funcs"] = '''
# 案例2：三种常用激活函数的 NumPy 实现
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))      # 压缩到(0,1)，像"概率"

def tanh(x):
    return np.tanh(x)                # 压缩到(-1,1)，零中心化

def relu(x):
    return np.maximum(0, x)          # 负数归零，正数不变（深度学习最常用）

xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("输入 x      :", xs)
print("sigmoid(x)  :", np.round(sigmoid(xs), 3))
print("tanh(x)     :", np.round(tanh(xs), 3))
print("relu(x)     :", relu(xs))
'''

SNIPPETS["forward_pass"] = '''
# 案例3：前向传播手算验证——数据如何一层层流过网络
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x  = np.array([0.5, 0.8])                 # 输入：2个特征
W1 = np.array([[0.1, 0.3], [0.2, 0.4]])   # 第1层权重 (2输入->2神经元)
b1 = np.array([0.1, 0.1])                 # 第1层偏置
W2 = np.array([0.5, 0.6])                 # 第2层权重 (2->1)
b2 = 0.2                                  # 第2层偏置

z1 = W1 @ x + b1                          # 第1层：加权求和
a1 = sigmoid(z1)                          # 第1层：激活
z2 = W2 @ a1 + b2                         # 第2层：加权求和
y  = sigmoid(z2)                          # 第2层：激活 = 最终输出

print("输入 x          =", x)
print("第1层加权和 z1   =", np.round(z1, 4))
print("第1层激活后 a1   =", np.round(a1, 4))
print("第2层加权和 z2   =", round(float(z2), 4))
print("最终输出 y       =", round(float(y), 4))
print("\\n前向传播 = 反复执行 [加权求和 -> 激活]，直到输出层")
'''

SNIPPETS["numpy_xor"] = '''
# 案例4：纯 NumPy 两层神经网络解决 XOR（异或）——单层感知机做不到的事
import numpy as np

np.random.seed(0)
X = np.array([[0,0],[0,1],[1,0],[1,1]])   # 4个样本
Y = np.array([[0],[1],[1],[0]])           # XOR真值：相同为0，不同为1

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 网络结构：2输入 -> 4隐藏神经元(sigmoid) -> 1输出(sigmoid)
W1 = np.random.randn(2, 4) * 0.5; b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.5; b2 = np.zeros((1, 1))
lr = 0.5                                   # 学习率
history = []

for epoch in range(1, 5001):
    # ---- 前向传播 ----
    z1 = X @ W1 + b1; a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2; y_pred = sigmoid(z2)
    loss = np.mean((y_pred - Y) ** 2)      # 均方误差
    history.append(loss)
    # ---- 反向传播（链式法则求梯度）----
    d_out = 2 * (y_pred - Y) / len(Y) * y_pred * (1 - y_pred)
    dW2 = a1.T @ d_out; db2 = d_out.sum(axis=0, keepdims=True)
    d_h = d_out @ W2.T * a1 * (1 - a1)
    dW1 = X.T @ d_h; db1 = d_h.sum(axis=0, keepdims=True)
    # ---- 梯度下降更新参数 ----
    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1
    if epoch in (1, 1000, 3000, 5000):
        print(f"epoch {epoch:4d} | loss = {loss:.4f}")

print("\\n训练完成！XOR 预测结果：")
for xi, yi, pi in zip(X, Y, y_pred):
    print(f"  输入{xi} -> 预测 {pi[0]:.3f} (四舍五入={int(pi[0]>0.5)})，真实值 {yi[0]}")

np.savez("assets/xor_artifacts.npz", history=np.array(history),
         W1=W1, b1=b1, W2=W2, b2=b2)
'''

SNIPPETS["sklearn_mlp_iris"] = '''
# 案例5：sklearn 多层感知机(MLP)分类鸢尾花——工程实战标准写法
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()                  # 标准化：神经网络对特征尺度敏感！
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(hidden_layer_sizes=(16, 8),  # 两个隐藏层：16和8个神经元
                      activation="relu", max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print(f"网络结构: 4输入 -> 16 -> 8 -> 3输出")
print(f"训练集准确率: {model.score(X_train, y_train):.1%}")
print(f"测试集准确率: {model.score(X_test, y_test):.1%}")
print(f"实际迭代轮数: {model.n_iter_}")
'''

SNIPPETS["sklearn_mlp_digits"] = '''
# 案例6：手写数字识别——神经网络的经典入门实战（8x8像素图像）
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import numpy as np

digits = load_digits()
X, y = digits.data, digits.target          # 1797张8x8图像，每张64个像素特征
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
model.fit(X_train, y_train)
acc = model.score(X_test, y_test)
print(f"数据集: {len(X)} 张手写数字图像 (8x8像素)")
print(f"网络结构: 64输入 -> 64 -> 32 -> 10输出(数字0-9)")
print(f"测试集准确率: {acc:.1%}")

pred = model.predict(X_test[:8])
print("\\n前8张测试图像识别结果:")
for i, (p, t) in enumerate(zip(pred, y_test[:8])):
    mark = "✓" if p == t else "✗"
    print(f"  图像{i+1}: 预测={p}, 真实={t}  {mark}")

np.savez("assets/digits_artifacts.npz",
         images=digits.images[:8], labels=y[:8],
         test_images=X_test[:8].reshape(-1, 8, 8),
         test_pred=pred, test_true=y_test[:8])
'''

SNIPPETS["torch_mlp"] = '''
# 案例7：PyTorch 实现深度神经网络——工业界主流框架的标准流程
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import numpy as np

torch.manual_seed(42)
X, y = make_moons(n_samples=600, noise=0.25, random_state=42)  # 月牙形非线性数据
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
X_tr = torch.tensor(X_tr, dtype=torch.float32); y_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
X_te = torch.tensor(X_te, dtype=torch.float32); y_te = torch.tensor(y_te, dtype=torch.float32).unsqueeze(1)

# 用 nn.Sequential 搭一个 2->16->16->1 的深度网络
model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),     # 隐藏层1：16个神经元
    nn.Linear(16, 16), nn.ReLU(),    # 隐藏层2：16个神经元
    nn.Linear(16, 1),                # 输出层（logit）
)
criterion = nn.BCEWithLogitsLoss()   # 二分类交叉熵损失
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

hist_loss, hist_acc = [], []
for epoch in range(1, 201):
    optimizer.zero_grad()            # 1.清空旧梯度
    out = model(X_tr)                # 2.前向传播
    loss = criterion(out, y_tr)      # 3.算损失
    loss.backward()                  # 4.反向传播（自动求梯度！）
    optimizer.step()                 # 5.更新参数
    hist_loss.append(loss.item())
    with torch.no_grad():
        acc = ((torch.sigmoid(model(X_te)) > 0.5).float() == y_te).float().mean().item()
    hist_acc.append(acc)
    if epoch in (1, 50, 100, 200):
        print(f"epoch {epoch:3d} | loss={loss.item():.4f} | 测试准确率={acc:.1%}")

print(f"\\n最终测试准确率: {hist_acc[-1]:.1%}")
np.savez("assets/torch_artifacts.npz", loss=np.array(hist_loss), acc=np.array(hist_acc),
         X=X, y=y)
'''

SNIPPETS["overfit_demo"] = '''
# 案例8：过拟合实验——网络越大越好吗？（训练/测试准确率对比）
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_moons(n_samples=300, noise=0.35, random_state=42)  # 噪声较大的数据
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=42)

print("隐藏层配置      | 训练准确率 | 测试准确率 | 差距(过拟合程度)")
results = []
for hidden in [(2,), (8,), (64,), (256, 256)]:
    m = MLPClassifier(hidden_layer_sizes=hidden, max_iter=3000, random_state=42)
    m.fit(X_tr, y_tr)
    tr, te = m.score(X_tr, y_tr), m.score(X_te, y_te)
    results.append((str(hidden), tr, te))
    print(f"{str(hidden):15s} |   {tr:.1%}   |   {te:.1%}   |  {tr-te:+.1%}")
print("\\n结论：网络过大时会'死记硬背'训练数据(含噪声)，测试表现反而下降——这就是过拟合")

import json
with open("assets/overfit_artifacts.json", "w") as f:
    json.dump(results, f)
'''

import subprocess, sys, os

results = {}
for sid, code in SNIPPETS.items():
    print(f"[RUN] {sid}", flush=True)
    # 每个案例独立子进程运行：避免 sklearn 与 torch 同进程的 OpenMP 冲突，
    # 也与学生"每个案例一个 Notebook"的真实使用方式一致
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    out = p.stdout.rstrip("\n")
    err = None if p.returncode == 0 else f"exit={p.returncode}: {p.stderr.strip()[-500:]}"
    results[sid] = {"code": code.strip("\n"), "output": out, "error": err}
    print(f"[{'OK' if err is None else 'FAIL'}] {sid}" + (f" {err}" if err else ""), flush=True)

with open("outputs.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("done:", len(results), "snippets")
