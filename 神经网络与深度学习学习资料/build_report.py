# -*- coding: utf-8 -*-
"""组装《神经网络与深度神经网络》HTML 学习资料（注入真实运行输出）"""
import json, html, datetime

with open("outputs.json", encoding="utf-8") as f:
    R = json.load(f)

def esc(s): return html.escape(s)

def block(sid):
    r = R[sid]
    out = esc(r["output"]) if r["output"] else ""
    out_html = f'<div class="out"><div class="out-tag">▶ 运行输出（真实执行结果）</div><pre>{out}</pre></div>' if out else ""
    return f'<div class="code-wrap"><div class="code-tag">Python 代码 · 已验证可执行</div><pre class="code">{esc(r["code"])}</pre>{out_html}</div>'

TODAY = datetime.date.today().strftime("%Y年%m月%d日")

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
       color: #1f2937; font-size: 11.5pt; line-height: 1.75; }
.cover { text-align: center; padding-top: 110px; page-break-after: always; }
.cover .badge { display:inline-block; background:#EEF2FF; color:#4338CA; border:1px solid #C7D2FE;
       border-radius:999px; padding:4px 18px; font-size:11pt; margin-bottom:26px; }
.cover h1 { font-size: 28pt; color:#111827; margin-bottom:14px; letter-spacing:1px; }
.cover h2 { font-size: 14pt; color:#6B7280; font-weight:400; margin-bottom:40px; }
.cover .meta { color:#9CA3AF; font-size:11pt; margin-top:70px; }
.cover .kpis { margin: 50px auto 0; display:flex; justify-content:center; gap:20px; }
.cover .kpi { width:145px; border:1.5px solid #E5E7EB; border-radius:12px; padding:16px 10px; }
.cover .kpi .num { font-size:21pt; font-weight:700; color:#7C3AED; }
.cover .kpi .lab { font-size:9.5pt; color:#6B7280; }
h2.sec { font-size: 17pt; color:#111827; margin: 26px 0 12px; padding: 8px 0 8px 14px;
         border-left: 5px solid #7C3AED; background: #FAF5FF; page-break-after: avoid; }
h3 { font-size: 13.5pt; color:#5B21B6; margin: 20px 0 8px; page-break-after: avoid; }
p { margin: 8px 0; text-align: justify; }
ul, ol { margin: 6px 0 6px 26px; }
li { margin: 4px 0; }
img.fig { width: 100%; margin: 12px 0 4px; border:1px solid #E5E7EB; border-radius:8px; page-break-inside: avoid; }
.figcap { text-align:center; color:#6B7280; font-size:9.5pt; margin-bottom:14px; }
.code-wrap { margin: 12px 0; page-break-inside: avoid; }
.code-tag { background:#4C1D95; color:#DDD6FE; font-size:8.5pt; padding:4px 12px;
            border-radius:8px 8px 0 0; display:inline-block; font-weight:600; }
pre.code { background:#0F172A; color:#E2E8F0; padding:14px 16px; border-radius:0 8px 8px 8px;
           font-family:"SF Mono","Menlo","Consolas",monospace; font-size:9.3pt; line-height:1.55;
           white-space:pre-wrap; }
.out { margin-top:-4px; }
.out-tag { background:#D1FAE5; color:#065F46; font-size:8.5pt; padding:3px 12px;
           border-radius:8px 8px 0 0; display:inline-block; font-weight:600; }
pre { white-space: pre-wrap; font-family:"SF Mono","Menlo","Consolas",monospace; }
.out pre { background:#F0FDF4; border:1px solid #BBF7D0; border-top:none; color:#14532D;
           padding:12px 16px; border-radius:0 8px 8px 8px; font-size:9.3pt; line-height:1.55; }
table { width:100%; border-collapse:collapse; margin:12px 0; font-size:10pt; page-break-inside: avoid; }
th { background:#5B21B6; color:#fff; padding:7px 10px; text-align:left; font-weight:600; }
td { border:1px solid #E5E7EB; padding:6px 10px; vertical-align:top; }
tr:nth-child(even) td { background:#FAF5FF; }
.tip { background:#F5F3FF; border-left:4px solid #7C3AED; border-radius:0 8px 8px 0;
       padding:10px 14px; margin:12px 0; font-size:10.5pt; page-break-inside: avoid; }
.tip b { color:#6D28D9; }
.warn { background:#FFF7ED; border-left:4px solid #EA580C; border-radius:0 8px 8px 0;
       padding:10px 14px; margin:12px 0; font-size:10.5pt; page-break-inside: avoid; }
.warn b { color:#C2410C; }
.goal { background:#ECFDF5; border-left:4px solid #059669; border-radius:0 8px 8px 0;
       padding:10px 14px; margin:12px 0; font-size:10.5pt; page-break-inside: avoid; }
.goal b { color:#047857; }
.toc { page-break-after: always; }
.toc h2 { font-size:18pt; margin-bottom:16px; color:#111827; }
.toc ol { font-size:11.5pt; line-height:2.0; }
.inline-code { background:#F1F5F9; border:1px solid #E2E8F0; border-radius:4px; padding:0 5px;
   font-family:"SF Mono","Menlo",monospace; font-size:10pt; color:#BE185D; }
.pb { page-break-before: always; }
.formula { background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:8px; padding:10px 16px;
   margin:10px 0; text-align:center; font-size:12pt; font-family:"SF Mono","Menlo",monospace;
   color:#1E3A8A; page-break-inside: avoid; }
"""

toc = """<ol>
<li>认识神经网络：从人脑到机器智能</li>
<li>一个神经元：感知机与 AND 门</li>
<li>激活函数：给网络注入"非线性"</li>
<li>前向传播：数据如何流过网络</li>
<li>损失函数与梯度下降：网络如何"学习"</li>
<li>反向传播：误差如何回传</li>
<li>深度神经网络：为什么要"深"</li>
<li>四个实战案例：从 XOR 到手写数字识别</li>
<li>CNN 一瞥与工业互联网应用</li>
<li>学习路线、常见误区与动手练习</li>
</ol>"""

S = []
A = S.append

A(f"""
<h2 class="sec" id="s1">1. 认识神经网络：从人脑到机器智能</h2>
<div class="goal"><b>本章目标：</b>搞清楚人工智能、机器学习、深度学习三者的关系；理解神经网络"模仿人脑"的基本思想；
知道它在工业互联网中能干什么。</div>
<p>先理清三个经常混用的词，它们是<b>层层包含</b>的关系：</p>
<table>
<tr><th>概念</th><th>一句话解释</th><th>生活类比</th></tr>
<tr><td><b>人工智能 (AI)</b></td><td>让机器表现出"智能"的大目标</td><td>"造一个会思考的机器"这个梦想</td></tr>
<tr><td><b>机器学习 (ML)</b></td><td>实现 AI 的主流方法：不写死规则，让机器从数据中自己找规律</td><td>不背答案，而是做大量练习题总结方法</td></tr>
<tr><td><b>深度学习 (DL)</b></td><td>机器学习的一个分支：用<b>多层神经网络</b>自动学习特征</td><td>练习题做得更深：不仅总结方法，还自己学会"看题眼"</td></tr>
</table>
<p>人脑约有 860 亿个神经元，每个神经元通过树突接收信号、细胞体处理、轴突传出信号。
科学家把这个过程抽象成一个极简的数学模型——<b>人工神经元</b>：把输入加权求和，再经过一个"激活函数"决定输出。
单个神经元很笨，但<b>把成千上万个神经元分层连接起来</b>，就能学会识别图像、听懂语音、预测设备故障。</p>
<img class="fig" src="assets/chart_neuron.png">
<div class="figcap">图1  生物神经元（左）与人工神经元（右）的对应关系：树突→输入，突触强度→权重，细胞体→求和+激活</div>
<div class="tip"><b>为什么工业互联网专业要学它？</b>工厂里的设备每秒钟都在产生数据：温度、振动、电流、产品照片。
传统方法靠老师傅经验判断"设备是不是要坏了""产品有没有缺陷"；而神经网络可以从历史数据中<b>自动学会这些判断</b>，
7×24 小时不知疲倦。这正是本课程 W5-W8 模块（MLP、CNN、ResNet、YOLO）的核心技术。</div>
""")

A(f"""
<h2 class="sec pb" id="s2">2. 一个神经元：感知机与 AND 门</h2>
<div class="goal"><b>本章目标：</b>看懂神经元的数学公式；亲手运行一个实现 AND 逻辑的神经元。</div>
<p>一个神经元只做两件事：</p>
<div class="formula">① 加权求和：z = w₁x₁ + w₂x₂ + … + b &nbsp;&nbsp;&nbsp; ② 激活输出：y = f(z)</div>
<p>用<b>调音台</b>来理解：每个输入 x 是一路音源，权重 w 是这路的音量旋钮（可正可负），偏置 b 是底噪门槛，
激活函数 f 决定"总音量超过多少才出声"。<b>训练神经网络，就是自动调节这些旋钮的过程。</b></p>
<img class="fig" src="assets/chart_perceptron.png">
<div class="figcap">图2  感知机结构：取 w₁=w₂=1、b=-1.5，恰好实现 AND 门</div>
<p>AND 门的规则是"两个输入都为 1，输出才为 1"。下面这段代码用<b>一个神经元</b>就实现了它——
注意观察加权和 z 与门槛 0 的关系：</p>
{block("neuron_and")}
<div class="warn"><b>感知机的局限：</b>1969 年明斯基证明，单层感知机连 XOR（异或：相同为0、不同为1）都学不会，
因为 XOR 无法用一条直线分开。这个结论曾让神经网络研究停滞十余年，直到<b>多层网络 + 反向传播</b>出现才被打破——
第 8 章案例 4 我们会亲手解决它。</div>
""")

A(f"""
<h2 class="sec pb" id="s3">3. 激活函数：给网络注入"非线性"</h2>
<div class="goal"><b>本章目标：</b>理解"没有激活函数，再多层也等于一层"；认识三种常用激活函数。</div>
<p>如果只有加权求和，那么无论叠多少层，整体仍然是"乘一个数再加一个数"的<b>线性变换</b>——
一条直线永远画不出弯曲的边界。激活函数引入<b>非线性</b>（弯曲），网络才能拟合现实世界中复杂的规律，
比如"振动频率与故障概率"之间那种弯弯曲曲的关系。</p>
<img class="fig" src="assets/chart_activations.png">
<div class="figcap">图3  四种激活函数曲线：Sigmoid/Tanh 把数值"压扁"，ReLU 把负数"砍掉"</div>
{block("activation_funcs")}
<table>
<tr><th>激活函数</th><th>公式</th><th>优点</th><th>缺点 / 使用建议</th></tr>
<tr><td>Sigmoid</td><td>1/(1+e⁻ˣ)</td><td>输出(0,1)，可当概率</td><td>深层时梯度消失；多用于二分类输出层</td></tr>
<tr><td>Tanh</td><td>(eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)</td><td>零中心化，收敛较快</td><td>同样梯度消失；RNN 中常见</td></tr>
<tr><td><b>ReLU</b></td><td>max(0, x)</td><td>计算极快、缓解梯度消失</td><td><b>隐藏层默认首选</b>；负区间神经元可能"死亡"</td></tr>
<tr><td>Leaky ReLU</td><td>x&gt;0?x:0.01x</td><td>负区间留小斜率，避免死亡</td><td>多一个超参数</td></tr>
</table>
<div class="tip"><b>一句话记住：</b>隐藏层无脑选 ReLU；二分类输出层用 Sigmoid；多分类输出层用 Softmax（把输出变成总和为1的概率分布）。</div>
""")

A(f"""
<h2 class="sec pb" id="s4">4. 前向传播：数据如何流过网络</h2>
<div class="goal"><b>本章目标：</b>能手动算出一个两层网络的输出；理解"层"的本质是矩阵乘法+激活。</div>
<p>把神经元分层排列、层间全连接，就得到<b>多层感知机（MLP）</b>。数据从输入层进入，
每经过一层就做一次"加权求和 → 激活"，直到输出层给出预测——这个过程叫<b>前向传播（Forward Propagation）</b>。
下图用一组具体数字演示（与案例3代码完全一致）：</p>
<img class="fig" src="assets/chart_forward.png">
<div class="figcap">图4  前向传播数值流：x=[0.5, 0.8] 经过两层计算得到 y≈0.706</div>
{block("forward_pass")}
<div class="tip"><b>矩阵视角：</b>代码中 <span class="inline-code">W1 @ x</span> 一次算出整层所有神经元的加权和——
这正是 NumPy/PyTorch 用矩阵运算的原因：GPU 最擅长并行做矩阵乘法，一层几千个神经元也能瞬间算完。</div>
""")

A(f"""
<h2 class="sec pb" id="s5">5. 损失函数与梯度下降：网络如何"学习"</h2>
<div class="goal"><b>本章目标：</b>理解损失函数是"打分器"、梯度下降是"改错方法"；记住学习率的作用。</div>
<p>前向传播给出预测后，需要一个<b>损失函数（Loss）</b>衡量"预测离正确答案有多远"。损失越大，模型越差。
训练的目标就是：<b>调整所有权重 w 和偏置 b，让损失尽可能小。</b></p>
<table>
<tr><th>任务类型</th><th>常用损失函数</th><th>直观含义</th></tr>
<tr><td>回归（预测数值，如设备剩余寿命）</td><td>均方误差 MSE = mean((预测-真实)²)</td><td>误差平方平均，大误差惩罚更重</td></tr>
<tr><td>分类（预测类别，如合格/缺陷）</td><td>交叉熵 CrossEntropy</td><td>正确类别的预测概率越低，惩罚越大</td></tr>
</table>
<p>怎么调参数？想象你<b>蒙着眼站在山上</b>，想走到谷底（损失最小处）。最稳妥的策略是：
用脚感受哪个方向最陡下坡，朝那个方向走一小步，重复——这就是<b>梯度下降（Gradient Descent）</b>。
"最陡下坡方向"在数学上就是<b>梯度的反方向</b>，"一小步"的长度就是<b>学习率（learning rate）</b>。</p>
<img class="fig" src="assets/chart_gd.png">
<div class="figcap">图5  损失曲面像山地，梯度下降从随机起点一步步走向谷底</div>
<div class="formula">参数更新公式：w ← w − lr × ∂L/∂w （沿负梯度方向走 lr 那么远）</div>
<div class="warn"><b>学习率是最关键的超参数：</b>太大→在谷底两侧来回震荡甚至发散；太小→训练慢如蜗牛。
实践中常从 0.01、0.001 试起，或用 Adam 等自适应优化器自动调节（案例7将用到）。</div>
""")

A(f"""
<h2 class="sec pb" id="s6">6. 反向传播：误差如何回传</h2>
<div class="goal"><b>本章目标：</b>理解链式法则如何把损失"分摊"到每个参数；知道框架替你做了什么。</div>
<p>梯度下降需要知道"损失对<b>每一个</b>参数的偏导数"。一个深度网络可能有上亿个参数，逐个求导不现实。
<b>反向传播（Backpropagation）</b>用微积分的<b>链式法则</b>，从输出层开始，把误差一层层往回传，
高效地算出所有参数的梯度：</p>
<img class="fig" src="assets/chart_backprop.png">
<div class="figcap">图6  前向算损失，反向传梯度：∂L/∂w = ∂L/∂a × ∂a/∂z × ∂z/∂w</div>
<p>用<b>考试复盘</b>类比：总分丢了 20 分（损失），要搞清楚每道题各扣了多少（梯度），
才知道下次该重点复习哪里（参数更新方向）。链式法则就是"把总扣分按比例分摊到每道题"的规则。</p>
<p>一个可以手算的小例子：设 y=0.7 是预测、真实值 t=1，损失 L=(y−t)²=0.09。
若 y=sigmoid(z)，则 ∂L/∂y = 2(y−t) = −0.6，∂y/∂z = y(1−y) = 0.21，
于是 ∂L/∂z = −0.6 × 0.21 = <b>−0.126</b>——负号告诉我们：增大 z 能减小损失。</p>
<div class="tip"><b>好消息：</b>PyTorch/TensorFlow 的<b>自动微分</b>会自动完成全部反向传播。
你只需写前向传播，调用 <span class="inline-code">loss.backward()</span>，所有梯度自动算好（案例7演示）。
但理解原理，你才能看懂"梯度消失/爆炸"等训练问题。</div>
""")

A(f"""
<h2 class="sec pb" id="s7">7. 深度神经网络：为什么要"深"</h2>
<div class="goal"><b>本章目标：</b>理解"深度=隐藏层多"带来的特征抽象能力；认识过拟合及其对策。</div>
<p>含 2 个及以上隐藏层的网络通常称为<b>深度神经网络（DNN）</b>。"深"不是目的，而是手段：
每一层把上一层的输出当作输入，<b>逐层组合出越来越抽象的特征</b>。</p>
<img class="fig" src="assets/chart_depth.png">
<div class="figcap">图7  浅层网络 vs 深度网络：层数越多，能表达的边界越复杂</div>
<img class="fig" src="assets/chart_hierarchy.png">
<div class="figcap">图8  图像识别中的特征层次：像素→边缘→纹理→部件→物体，全部自动学出</div>
<p>这解释了深度学习相对传统机器学习的最大优势：<b>不再需要人工设计特征</b>。
传统方法要工程师手动定义"振动信号的均方根、峭度…"，而深度网络直接从原始数据中学出最有用的表示。</p>
<h3>7.1 过拟合：网络不是越大越好</h3>
<p>网络太大、数据太少时，它会<b>死记硬背训练数据（连噪声都背下来）</b>，考试（测试集）反而考砸——这就是<b>过拟合</b>。
下面用真实实验观察：同一份带噪声数据，四种规模的网络表现差异巨大：</p>
{block("overfit_demo")}
<img class="fig" src="assets/chart_overfit.png">
<div class="figcap">图9  决策边界直观对比：欠拟合边界太直，过拟合边界扭曲着去迁就每个噪声点</div>
<table>
<tr><th>过拟合对策</th><th>做法</th><th>类比</th></tr>
<tr><td>更多数据 / 数据增强</td><td>图像旋转、裁剪、加噪声</td><td>多做不同类型的练习题</td></tr>
<tr><td>Dropout</td><td>训练时随机"关闭"一部分神经元</td><td>学习小组随机抽人答题，防止依赖个别人</td></tr>
<tr><td>早停 (Early Stopping)</td><td>验证集损失不再下降就停止训练</td><td>复习到边际收益为零就休息</td></tr>
<tr><td>正则化 (L2)</td><td>损失中惩罚过大的权重</td><td>禁止"走极端"的解题套路</td></tr>
<tr><td>减小网络</td><td>减少层数/神经元数</td><td>用更简洁的方法解题</td></tr>
</table>
""")

A(f"""
<h2 class="sec pb" id="s8">8. 四个实战案例：从 XOR 到手写数字识别</h2>
<div class="goal"><b>本章目标：</b>亲手跑通四个由浅入深的完整案例，把前 7 章概念全部串起来。
建议每个案例都在 Jupyter 中逐段运行、修改参数观察变化。</div>

<h3>8.1 案例一：纯 NumPy 两层网络攻克 XOR</h3>
<p>不用任何机器学习库，手写前向传播、反向传播、梯度下降的完整循环。
这是理解"训练"本质的最佳练习——<b>读懂这 40 行，就读懂了所有深度学习框架的内核</b>：</p>
{block("numpy_xor")}
<img class="fig" src="assets/chart_xor.png">
<div class="figcap">图10  真实训练结果：loss 从 0.269 降到 0.0019，弯曲的决策边界正确分开 4 个样本</div>

<h3 class="pb">8.2 案例二：sklearn MLP 分类鸢尾花（工程标准写法）</h3>
<p>理解原理后，工程上用 scikit-learn 几行即可建模。注意<b>标准化</b>这一步：
神经网络对特征尺度非常敏感，量纲差异大会导致训练缓慢甚至不收敛：</p>
{block("sklearn_mlp_iris")}

<h3>8.3 案例三：手写数字识别（图像入门）</h3>
<p>把 8×8 像素图像拉平成 64 维向量喂给 MLP，就能识别手写数字。
注意输出中第 5 张图把"3"误判为"2"——<b>真实模型总会犯错</b>，分析错误样本是改进模型的第一步：</p>
{block("sklearn_mlp_digits")}
<img class="fig" src="assets/chart_digits.png">
<div class="figcap">图12  8 张测试图像实测：7 对 1 错，测试集整体准确率 96.9%</div>

<h3 class="pb">8.4 案例四：PyTorch 深度网络（工业界主流框架）</h3>
<p>PyTorch 用<b>计算图 + 自动微分</b>替你完成反向传播。标准训练五步曲：
<span class="inline-code">zero_grad → forward → loss → backward → step</span>，务必背下来：</p>
{block("torch_mlp")}
<img class="fig" src="assets/chart_training.png">
<div class="figcap">图11  真实训练曲线：200 轮后损失 0.695→0.139，测试准确率 50.6%→93.3%</div>
<div class="tip"><b>四个案例的递进关系：</b>案例1 手写一切（懂原理）→ 案例2/3 用 sklearn（会工具）→
案例4 用 PyTorch（进工业界）。后续课程 W5《MLP神经网络》、W6《CNN/LSTM》实训正是沿这条路线展开。</div>
""")

A(f"""
<h2 class="sec pb" id="s9">9. CNN 一瞥与工业互联网应用</h2>
<div class="goal"><b>本章目标：</b>理解卷积"滑动窗口提特征"的思想；建立专业知识与后续课程的连接。</div>
<p>全连接网络处理图像有个致命问题：一张 224×224 彩色图有 15 万个像素，第一层就要上亿参数。
<b>卷积神经网络（CNN）</b>用两个巧招解决：<b>局部连接</b>（每个神经元只看一小块区域）和
<b>权值共享</b>（同一个卷积核扫遍全图）。卷积核像一个"特征探测器"，在图像上滑动，
逐块做加权求和，输出<b>特征图</b>：</p>
<img class="fig" src="assets/chart_cnn.png">
<div class="figcap">图13  卷积真实数值演示：5×5 输入 ∗ 3×3 边缘检测核 → 3×3 特征图</div>
<p>多个卷积核就能探测多种特征（横边、竖边、纹理…），堆叠多层后再交给全连接层分类。
CNN 之后还有池化（降采样）、批归一化等组件，课程 W6-W8 会逐一展开。</p>
<img class="fig" src="assets/chart_industry.png">
<div class="figcap">图14  本专业三大应用方向：预测性维护、缺陷检测、能耗优化</div>
<table>
<tr><th>工业场景</th><th>数据类型</th><th>适用网络</th><th>课程衔接</th></tr>
<tr><td>设备预测性维护</td><td>振动/温度时序</td><td>LSTM / Transformer</td><td>W6 CNN或LSTM</td></tr>
<tr><td>产品表面缺陷检测</td><td>工业相机图像</td><td>CNN / YOLO</td><td>W7 ResNet迁移、W8 YOLO</td></tr>
<tr><td>工艺能耗优化</td><td>多源工况表格</td><td>MLP 回归</td><td>W5 MLP神经网络</td></tr>
</table>
""")

A(f"""
<h2 class="sec pb" id="s10">10. 学习路线、常见误区与动手练习</h2>
<h3>10.1 建议学习路线（配合本课程进度）</h3>
<table>
<tr><th>阶段</th><th>内容</th><th>对应本资料</th><th>检验标准</th></tr>
<tr><td>第1步</td><td>Python + NumPy 基础</td><td>先修《Python编程基础学习报告》</td><td>能独立写矩阵运算</td></tr>
<tr><td>第2步</td><td>神经元→前向→反向→梯度下降</td><td>第2-6章 + 案例1</td><td>能手算两层网络输出</td></tr>
<tr><td>第3步</td><td>sklearn / PyTorch 建模</td><td>第7-8章 + 案例2/3/4</td><td>能独立完成分类任务全流程</td></tr>
<tr><td>第4步</td><td>CNN 与工业实战</td><td>第9章 + 课程W6-W8实训</td><td>完成一个缺陷检测小项目</td></tr>
</table>
<h3>10.2 新手常见误区</h3>
<table>
<tr><th>误区</th><th>正解</th></tr>
<tr><td>"网络越深越大越好"</td><td>先小后大，用验证集监控过拟合（第7章实验）</td></tr>
<tr><td>"训练准确率高=模型好"</td><td>只看<b>测试集</b>表现；训练集高可能是死记硬背</td></tr>
<tr><td>"损失不降就是代码错了"</td><td>先查学习率、特征是否标准化、标签是否正确</td></tr>
<tr><td>"深度学习不需要数学"</td><td>至少理解导数/链式法则/矩阵乘法的<b>含义</b>，才能调试训练问题</td></tr>
<tr><td>"直接调大模型就行"</td><td>工业现场数据少、噪声大，小模型+好特征往往更实用</td></tr>
</table>
<h3>10.3 动手练习（由易到难）</h3>
<ol>
<li><b>改参数：</b>把案例1的 b 从 −1.5 改成 −0.5，AND 门会变成什么门？（提示：OR）运行验证。</li>
<li><b>换激活：</b>把案例4隐藏层的 sigmoid 换成 relu（注意梯度公式也要改），观察收敛速度。</li>
<li><b>调结构：</b>把案例3的隐藏层从 (64,32) 改成 (16,)，准确率下降多少？再改成 (256,256) 呢？</li>
<li><b>调学习率：</b>把案例7的 lr 从 0.01 改成 1.0 和 0.0001，分别观察损失曲线。</li>
<li><b>综合挑战：</b>用 sklearn 的 <span class="inline-code">make_circles</span> 生成环形数据，
训练一个 MLP 达到 95% 以上测试准确率，并画出决策边界。</li>
</ol>
<div class="tip"><b>给大一新生的话：</b>神经网络没有魔法，它就是"矩阵乘法 + 求导 + 循环"。
把本资料 8 个案例全部亲手敲一遍、改一遍，你就已经超过了大多数只看过视频的同学。
下一步，带着这些基础进入课程 W5 实训，去解决真实的工业问题。</div>
""")

HTML = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>神经网络与深度神经网络 · 学习资料</title><style>{CSS}</style></head>
<body>
<div class="cover">
  <div class="badge">工业互联网应用专业 · AI应用技术基础 · 先修自学资料</div>
  <h1>神经网络与<br>深度神经网络</h1>
  <h2>—— 写给大一新生的图解入门讲义 ——</h2>
  <div class="kpis">
    <div class="kpi"><div class="num">10</div><div class="lab">章系统讲解</div></div>
    <div class="kpi"><div class="num">14</div><div class="lab">原创中文图表</div></div>
    <div class="kpi"><div class="num">8</div><div class="lab">个可执行案例</div></div>
    <div class="kpi"><div class="num">5</div><div class="lab">道动手练习</div></div>
  </div>
  <div class="meta">生成日期：{TODAY}<br>环境：Python 3.12 · NumPy 2.4 · scikit-learn 1.9 · PyTorch 2.14<br>
  所有代码均真实运行，输出附于代码下方</div>
</div>
<div class="toc"><h2>目录</h2>{toc}</div>
{''.join(S)}
</body></html>"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(HTML)
print("report.html written,", len(HTML), "chars")
