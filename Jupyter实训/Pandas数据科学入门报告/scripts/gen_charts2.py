# -*- coding: utf-8 -*-
"""生成《Pandas 数据科学入门报告》图表（第 11~18 张）"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os, time

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

C_BLUE, C_AMBER, C_GREEN, C_RED, C_PURPLE, C_GRAY = "#2563EB", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#64748B"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved:", name)


def make_students():
    df = pd.DataFrame({
        "学号": ["S2024001", "S2024002", "S2024003", "S2024004", "S2024005",
               "S2024006", "S2024007", "S2024008", "S2024009", "S2024010"],
        "姓名": ["王小明", "李小红", "张小刚", "刘小丽", "陈小强",
               "赵小芳", "孙小杰", "周小婷", "吴小浩", "郑小雪"],
        "性别": ["男", "女", "男", "女", "男", "女", "男", "女", "男", "女"],
        "班级": ["AI2401", "AI2401", "AI2401", "AI2401", "AI2401",
               "AI2402", "AI2402", "AI2402", "AI2402", "AI2402"],
        "数学": [85, 92, 78, 90, 66, 88, 94, 82, 75, 96],
        "英语": [88, 95, 82, 84, 70, 91, 86, 93, 68, 98],
        "Python": [92, 89, 85, 91, 74, 95, 90, 88, 80, 97],
        "出勤率": [0.95, 1.00, np.nan, 0.92, 0.88, 0.97, 1.00, np.nan, 0.90, 0.98],
    })
    df.loc[[2, 4], ["数学", "英语"]] = df.loc[[2, 4], ["数学", "英语"]].astype(float)
    df.loc[4, "Python"] = np.nan
    return df


# ============================================================
# 图 11：pivot_table 透视表热力图（班级 × 性别）
# ============================================================
def fig11_pivot_heatmap():
    df = make_students()
    pt = df.pivot_table(index="班级", columns="性别", values=["数学", "Python"], aggfunc="mean").round(1)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    mat = pt["数学"].values  # 2x2
    im = ax.imshow(mat, cmap="Blues", vmin=60, vmax=100)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["女", "男"], fontsize=12)
    ax.set_yticks([0, 1]); ax.set_yticklabels(pt.index, fontsize=12)
    ax.set_xlabel("性别（columns 维度）", fontsize=11)
    ax.set_ylabel("班级（index 维度）", fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"数学均分\n{mat[i, j]:.1f}分", ha="center", va="center",
                    fontsize=11.5, fontweight="bold",
                    color="white" if mat[i, j] > 88 else "#0F172A")
    ax.set_title("df.pivot_table(index='班级', columns='性别', values='数学',\naggfunc='mean')：二维交叉透视，颜色越深分数越高",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="平均分")
    save(fig, "11-pivot-heatmap.png")


# ============================================================
# 图 12：时间序列 + 7 日滚动均线
# ============================================================
def fig12_timeseries():
    rng = pd.date_range("2026-09-01", periods=60, freq="D")
    np.random.seed(7)
    trend = np.linspace(120, 180, 60)
    noise = np.random.normal(0, 18, 60)
    weekly = np.where(rng.dayofweek >= 5, 35, 0)  # 周末销量提升
    sales = pd.Series((trend + noise + weekly).round(), index=rng, name="销量")
    roll = sales.rolling(window=7).mean()

    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.plot(sales.index, sales.values, color="#94A3B8", lw=1.2, alpha=0.85, label="日销量（原始）")
    ax.plot(roll.index, roll.values, color=C_RED, lw=2.6, label="7 日滚动均值 rolling(7).mean()")
    ax.fill_between(sales.index, sales.values, roll.values, color=C_BLUE, alpha=0.08)
    for d in sales.index[sales.index.dayofweek >= 5]:
        ax.axvline(d, color="#FDE68A", lw=0.8, alpha=0.5, zorder=0)
    ax.set_title("时间序列：原始日销量 + 7 日滚动均线（黄色竖带 = 周末）",
                 fontsize=12.5, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlabel("日期"); ax.set_ylabel("销量（件）")
    ax.legend(fontsize=10.5, loc="upper left")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "12-timeseries.png")


# ============================================================
# 图 13：相关性热力图
# ============================================================
def fig13_corr_heatmap():
    df = make_students()[["数学", "英语", "Python", "出勤率"]]
    corr = df.corr(numeric_only=True).round(2)
    fig, ax = plt.subplots(figsize=(7, 5.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, fontsize=11.5)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=11.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color="white" if abs(v) > 0.55 else "#0F172A")
    ax.set_title("df.corr() 相关性热力图：红色正相关 · 蓝色负相关\n出勤率与三科成绩均呈明显正相关 → “出勤很重要”有数据支撑",
                 fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    fig.colorbar(im, ax=ax, shrink=0.82, label="皮尔逊相关系数 r")
    save(fig, "13-corr-heatmap.png")


# ============================================================
# 图 14：多子图 —— 各科成绩分布
# ============================================================
def fig14_subplots_grid():
    df = make_students()
    subjects = ["数学", "英语", "Python", "出勤率"]
    colors = [C_BLUE, C_AMBER, C_GREEN, C_PURPLE]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
    for ax, sub, c in zip(axes.flat, subjects, colors):
        data = df[sub].dropna()
        bins = np.arange(60, 101, 5) if sub != "出勤率" else np.arange(0.85, 1.011, 0.03)
        ax.hist(data, bins=bins, color=c, alpha=0.82, edgecolor="white")
        mean_v = data.mean()
        ax.axvline(mean_v, color=C_RED, ls="--", lw=1.6)
        ax.text(mean_v, ax.get_ylim()[1] * 0.92, f"均值 {mean_v:.1f}",
                color=C_RED, fontsize=9.5, ha="center", fontweight="bold")
        ax.set_title(f"{sub} 分布 hist()", fontsize=11.5, color=c, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("df.hist() 思想：一次看全每列数据的分布形态（2×2 子图布局）",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, "14-subplots-grid.png")


# ============================================================
# 图 15：dtype 内存优化对比（真实测得）
# ============================================================
def fig15_memory_dtype():
    n = 1_000_000
    np.random.seed(1)
    df_big = pd.DataFrame({
        "城市": np.random.choice(["北京", "上海", "广州", "深圳", "杭州"], n),
        "销量": np.random.randint(1, 500, n),
        "金额": np.random.uniform(10, 5000, n),
    })
    mem_before = df_big.memory_usage(deep=True).sum() / 1024**2

    opt = pd.DataFrame({
        "城市": df_big["城市"].astype("category"),
        "销量": df_big["销量"].astype("int32"),
        "金额": df_big["金额"].astype("float32"),
    })
    mem_after = opt.memory_usage(deep=True).sum() / 1024**2

    detail_before = df_big.memory_usage(deep=True) / 1024**2
    detail_after = opt.memory_usage(deep=True) / 1024**2

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    cols = ["城市(object)", "销量(int64)", "金额(float64)"]
    vals = [detail_before["城市"], detail_before["销量"], detail_before["金额"]]
    cols2 = ["城市(category)", "销量(int32)", "金额(float32)"]
    vals2 = [detail_after["城市"], detail_after["销量"], detail_after["金额"]]
    x = np.arange(3); w = 0.38
    ax.bar(x - w / 2, vals, w, color="#EF4444", alpha=0.85, label="优化前（默认 dtype）")
    ax.bar(x + w / 2, vals2, w, color=C_GREEN, alpha=0.85, label="优化后")
    for xi, v in zip(x - w / 2, vals):
        ax.text(xi, v + 0.5, f"{v:.1f} MB", ha="center", fontsize=10, fontweight="bold")
    for xi, v in zip(x + w / 2, vals2):
        ax.text(xi, v + 0.5, f"{v:.1f} MB", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n→\n{b}" for a, b in zip(cols, cols2)], fontsize=9.5)
    ax.set_ylabel("内存占用（MB）", fontsize=11)
    ax.set_title("100 万行数据逐列内存对比（真实测得）", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    bars = ax.barh(["优化前", "优化后"], [mem_before, mem_after],
                   color=["#EF4444", C_GREEN], alpha=0.88, height=0.5)
    for b, v in zip(bars, [mem_before, mem_after]):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f} MB",
                va="center", fontsize=12, fontweight="bold")
    ratio = mem_before / mem_after
    ax.set_xlim(0, mem_before * 1.22)
    ax.set_title(f"总体：{ratio:.1f}× 内存压缩", fontsize=13, fontweight="bold", color=C_GREEN)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("第 10 章预告：选对 dtype，同一个 DataFrame 体积直降数倍",
                 fontsize=13.5, fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "15-memory-dtype.png")
    return mem_before, mem_after


# ============================================================
# 图 16：向量化 vs Python 循环（真实计时）
# ============================================================
def fig16_vectorize_speed():
    n = 5_000_000
    np.random.seed(2)
    s = pd.Series(np.random.uniform(1, 100, n))

    t0 = time.perf_counter()
    total = 0.0
    for v in s:  # 逐元素 Python 循环
        total += v * 2 + 1
    t_loop = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = s * 2 + 1  # 向量化运算
    t_vec = time.perf_counter() - t0

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ["Python for 循环\n（逐元素累加）", "pandas 向量化\ns * 2 + 1"]
    times = [t_loop, t_vec]
    bars = ax.bar(labels, times, width=0.5, color=["#EF4444", C_GREEN], alpha=0.9)
    for b, v in zip(bars, times):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15,
                f"{v * 1000:.1f} ms", ha="center", fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylabel("耗时（秒，对数刻度）", fontsize=11)
    ax.set_ylim(t_vec / 8, t_loop * 4)
    speedup = t_loop / t_vec
    ax.set_title(f"500 万行数据“×2+1”运算耗时（真实计时）：向量化快 {speedup:.0f} 倍",
                 fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.5, 0.06, "结论：能让 pandas 整列算的，绝不要写 for 循环 —— 这就是“向量化思维”",
            transform=ax.transAxes, ha="center", fontsize=11, color=C_RED, fontweight="bold")
    save(fig, "16-vectorize-speed.png")
    return t_loop, t_vec


# ============================================================
# 综合案例数据（与报告演示脚本同 seed，保持一致）
# ============================================================
def make_orders():
    np.random.seed(2024)
    rng = pd.date_range("2026-05-01", periods=180, freq="D")
    categories = ["手机数码", "家电", "服饰鞋包", "食品生鲜", "图书文教"]
    cities = ["北京", "上海", "广州", "成都"]
    base = {"手机数码": 900, "家电": 1300, "服饰鞋包": 450, "食品生鲜": 180, "图书文教": 90}
    rows = []
    for d in rng:
        for _ in range(np.random.poisson(14)):
            cat = np.random.choice(categories, p=[0.22, 0.18, 0.30, 0.22, 0.08])
            month_boost = 1.0 + 0.35 * (d.month - 5) + (0.5 if d.day in (18, 19, 20) else 0)
            qty = np.random.randint(1, 4)
            price = np.random.normal(base[cat], base[cat] * 0.25)
            price = max(price, base[cat] * 0.3) * month_boost
            rows.append({
                "订单日期": d, "品类": cat,
                "城市": np.random.choice(cities, p=[0.32, 0.30, 0.22, 0.16]),
                "单价": round(price, 1), "数量": qty,
                "金额": round(price * qty, 1),
            })
    df = pd.DataFrame(rows)
    df.loc[df.sample(frac=0.008, random_state=3).index, "金额"] = np.nan  # 注入缺失
    return df


# ============================================================
# 图 17：综合案例 2×2 分析仪表盘
# ============================================================
def fig17_capstone_dashboard():
    df = make_orders().dropna(subset=["金额"])
    df["月份"] = df["订单日期"].dt.to_period("M").astype(str)
    monthly = df.groupby("月份")["金额"].sum() / 10000
    cat = df.groupby("品类")["金额"].sum().sort_values(ascending=False)
    city_cnt = df["城市"].value_counts()
    df["客单价"] = df["金额"] / df["数量"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    ax = axes[0, 0]
    ax.plot(monthly.index, monthly.values, "-o", color=C_BLUE, lw=2.4, ms=7)
    for xi, v in zip(monthly.index, monthly.values):
        ax.text(xi, v + 1.2, f"{v:.1f}万", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("① 月度销售额趋势（万元）", fontsize=12.5, fontweight="bold", color=C_BLUE)
    ax.grid(alpha=0.3); ax.set_ylim(0, monthly.max() * 1.2)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    wedges, *_ = ax.pie(cat.values, labels=cat.index, autopct="%1.1f%%",
                        startangle=90, counterclock=False,
                        colors=[C_BLUE, C_AMBER, C_GREEN, C_PURPLE, C_GRAY],
                        textprops={"fontsize": 10.5},
                        wedgeprops={"edgecolor": "white", "lw": 1.6})
    ax.set_title("② 品类销售额占比", fontsize=12.5, fontweight="bold", color=C_AMBER)

    ax = axes[1, 0]
    bars = ax.bar(city_cnt.index, city_cnt.values,
                  color=[C_BLUE, C_GREEN, C_AMBER, C_PURPLE], alpha=0.9, width=0.55)
    for b, v in zip(bars, city_cnt.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 30, f"{v}单",
                ha="center", fontsize=10.5, fontweight="bold")
    ax.set_title("③ 各城市订单量", fontsize=12.5, fontweight="bold", color=C_GREEN)
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, city_cnt.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    ax.hist(df["客单价"].clip(upper=6000), bins=40, color=C_PURPLE, alpha=0.85, edgecolor="white")
    ax.axvline(df["客单价"].mean(), color=C_RED, ls="--", lw=1.8)
    ax.text(df["客单价"].mean() + 120, ax.get_ylim()[1] * 0.9,
            f"平均客单价\n{df['客单价'].mean():.0f} 元", color=C_RED, fontsize=10, fontweight="bold")
    ax.set_title("④ 客单价分布", fontsize=12.5, fontweight="bold", color=C_PURPLE)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("综合实战：某电商 2026 年 5—10 月订单分析仪表盘（约 2500 条真实模拟订单）",
                 fontsize=14.5, fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "17-capstone-dashboard.png")


# ============================================================
# 图 18：学习路线图
# ============================================================
def fig18_learning_path():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")
    steps = [
        ("第 1 周", "核心结构", "Series · DataFrame · Index\n创建与读写文件", C_BLUE, 1.0, 0.8),
        ("第 2 周", "取数选择", "loc · iloc · 布尔索引\nquery · 排序", C_GREEN, 2.6, 1.7),
        ("第 3 周", "数据清洗", "isna · dropna · fillna\nduplicated · astype · str", C_AMBER, 4.2, 2.6),
        ("第 4 周", "变换聚合", "groupby · agg\npivot_table · map/apply", C_PURPLE, 5.8, 3.5),
        ("第 5 周", "可视化", "plot 折线/柱状/饼图\n.hist() · corr 热力图", C_RED, 7.4, 4.4),
        ("第 6 周", "进阶实战", "时间序列 · resample\ndtype 优化 · 向量化", "#0891B2", 9.0, 5.3),
    ]
    for i, (wk, name, detail, color, x, y) in enumerate(steps):
        box = FancyBboxPatch((x - 0.05, y - 0.55), 2.4, 1.7,
                             boxstyle="round,pad=0.12,rounding_size=0.2",
                             fc="white", ec=color, lw=2)
        ax.add_patch(box)
        ax.add_patch(mpatches.FancyBboxPatch((x - 0.05, y + 0.72), 2.4, 0.44,
                    boxstyle="round,pad=0.02", fc=color, ec=color))
        ax.text(x + 1.15, y + 0.94, wk, ha="center", va="center", fontsize=10,
                color="white", fontweight="bold")
        ax.text(x + 1.15, y + 0.36, name, ha="center", va="center", fontsize=12.5,
                color=color, fontweight="bold")
        ax.text(x + 1.15, y - 0.16, detail, ha="center", va="center", fontsize=9, color="#334155")
        if i < len(steps) - 1:
            ax.annotate("", xy=(steps[i + 1][4] - 0.1, steps[i + 1][5] + 0.35),
                        xytext=(x + 2.3, y + 0.35),
                        arrowprops=dict(arrowstyle="-|>", lw=2, color="#94A3B8",
                                        connectionstyle="arc3,rad=0.2"))
    ax.text(6.0, 7.45, "大一新生 Pandas 六周登顶路线 —— 每周 3 小时，边学边敲", ha="center",
            fontsize=14, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.5", fc="#EFF6FF", ec=C_BLUE, lw=1.4))
    ax.text(6.0, 0.25, "终点线：独立完成一份“读取 → 清洗 → 分析 → 可视化”的完整数据分析报告",
            ha="center", fontsize=11, color=C_GRAY, style="italic")
    save(fig, "18-learning-path.png")


if __name__ == "__main__":
    fig11_pivot_heatmap()
    fig12_timeseries()
    fig13_corr_heatmap()
    fig14_subplots_grid()
    fig15_memory_dtype()
    fig16_vectorize_speed()
    fig17_capstone_dashboard()
    fig18_learning_path()
    print("第二批 8 张图完成")
