# -*- coding: utf-8 -*-
"""生成《Pandas 数据科学入门报告》图表（第 1~10 张）"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
os.makedirs(OUT, exist_ok=True)

# ---------- 全局样式 ----------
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


# ============================================================
# 图 1：pandas 在数据科学工具栈中的位置
# ============================================================
def fig01_ecosystem():
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    layers = [
        ("业务层｜报表 · 仪表盘 · 决策支持", 8.6, "#FDE68A", "#92400E"),
        ("建模层｜scikit-learn · XGBoost · PyTorch", 6.9, "#DDD6FE", "#5B21B6"),
        ("数据处理层｜NumPy · SciPy · Pandas（本报告主角）", 5.2, "#BFDBFE", "#1E3A8A"),
        ("存储层｜CSV · Excel · JSON · 数据库 · Parquet", 3.5, "#DCFCE7", "#14532D"),
        ("采集层｜爬虫 · API · 传感器 · 日志", 1.8, "#FEE2E2", "#7F1D1D"),
    ]
    for text, y, fc, ec in layers:
        box = FancyBboxPatch((0.6, y - 0.85), 8.8, 1.55,
                             boxstyle="round,pad=0.12,rounding_size=0.25",
                             fc=fc, ec=ec, lw=1.6)
        ax.add_patch(box)
        ax.text(5.0, y, text, ha="center", va="center", fontsize=13,
                color=ec, fontweight="bold")

    # 突出 pandas
    hl = FancyBboxPatch((0.42, 4.22), 9.16, 2.1, boxstyle="round,pad=0.1,rounding_size=0.3",
                        fc="none", ec=C_BLUE, lw=2.4, linestyle=(0, (5, 3)))
    ax.add_patch(hl)
    ax.annotate("", xy=(5.0, 4.35), xytext=(5.0, 3.0),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=C_BLUE))
    ax.annotate("", xy=(5.0, 7.2), xytext=(5.0, 6.35),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=C_BLUE))
    ax.text(5.0, 9.55, "Pandas = 数据科学的“中央枢纽”：承上启下，一手承接采集数据，一手供给建模燃料",
            ha="center", fontsize=11.5, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.45", fc="#EFF6FF", ec=C_BLUE, lw=1.2))
    save(fig, "01-ecosystem.png")


# ============================================================
# 图 2：Series 与 DataFrame 结构解剖
# ============================================================
def fig02_structure():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6),
                             gridspec_kw={"width_ratios": [1, 1.75]})
    ax = axes[0]; ax.set_xlim(0, 6); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title("Series：一维 + 标签", fontsize=13.5, fontweight="bold", color=C_BLUE, pad=12)
    box = FancyBboxPatch((1.1, 0.7), 3.2, 4.6, boxstyle="round,pad=0.1",
                         fc="#DBEAFE", ec=C_BLUE, lw=1.6)
    ax.add_patch(box)
    vals = ["85", "92", "78", "90"]
    for i, v in enumerate(vals):
        ax.text(2.7, 4.55 - i * 1.0, v, ha="center", va="center", fontsize=12.5, color="#0F172A")
    for i, idx in enumerate(["0", "1", "2", "3"]):
        ax.text(0.55, 4.55 - i * 1.0, idx, ha="center", va="center", fontsize=11.5,
                color=C_AMBER, fontweight="bold")
    ax.text(2.7, 0.28, "values（NumPy 数组）", ha="center", fontsize=10, color=C_GRAY)
    ax.annotate("index（索引标签）", xy=(0.75, 5.45), fontsize=10.5, color=C_AMBER,
                fontweight="bold", ha="center")
    ax.text(2.7, 6.3, 'dtype: int64 · name: "数学"', ha="center", fontsize=10, color=C_PURPLE)

    ax = axes[1]; ax.set_xlim(0, 11); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title("DataFrame：多个 Series 按列拼成的“表格容器”", fontsize=13.5,
                 fontweight="bold", color=C_PURPLE, pad=12)
    cols = ["姓名", "数学", "英语", "Python"]
    colx = [2.1, 4.2, 6.3, 8.4]
    for cx, name in zip(colx, cols):
        box = FancyBboxPatch((cx - 0.95, 5.1), 1.9, 0.75, boxstyle="round,pad=0.05",
                             fc="#EDE9FE", ec=C_PURPLE, lw=1.3)
        ax.add_patch(box)
        ax.text(cx, 5.47, name, ha="center", va="center", fontsize=11.5,
                color="#4C1D95", fontweight="bold")
    data = [["小明", 85, 88, 92], ["小红", 92, 95, 89], ["小刚", 78, 82, 85], ["小丽", 90, 84, 91]]
    for r, row in enumerate(data):
        y = 4.35 - r * 0.95
        ax.text(0.55, y, f"行{r}", ha="center", va="center", fontsize=10.5,
                color=C_AMBER, fontweight="bold")
        for cx, cell in zip(colx, row):
            ax.add_patch(mpatches.Rectangle((cx - 0.95, y - 0.38), 1.9, 0.8,
                                            fc="#F8FAFC" if r % 2 else "#EFF6FF",
                                            ec="#CBD5E1", lw=0.8))
            ax.text(cx, y, str(cell), ha="center", va="center", fontsize=11, color="#0F172A")
    ax.annotate("columns（列标签）", xy=(5.2, 6.35), fontsize=10.5, color=C_PURPLE,
                fontweight="bold", ha="center")
    ax.annotate("index（行标签）", xy=(0.55, 5.0), fontsize=10.5, color=C_AMBER,
                fontweight="bold", ha="center")
    ax.text(5.4, 0.15, "每一列本质上是一个 Series；行+列交叉定位一个单元格（元素）",
            ha="center", fontsize=10.5, color=C_GRAY)
    save(fig, "02-structure.png")


# ============================================================
# 图 3：数据 IO 全景（读入 / 导出）
# ============================================================
def fig03_io():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")

    core = FancyBboxPatch((4.6, 3.1), 2.8, 1.8, boxstyle="round,pad=0.15,rounding_size=0.3",
                          fc=C_BLUE, ec="#1E3A8A", lw=1.6)
    ax.add_patch(core)
    ax.text(6.0, 4.0, "pandas\nDataFrame", ha="center", va="center", fontsize=14,
            color="white", fontweight="bold")

    sources = [("CSV / TSV", "read_csv", 0.6, 6.6), ("Excel", "read_excel", 0.6, 4.6),
               ("JSON / API", "read_json", 0.6, 2.6), ("SQL 数据库", "read_sql", 3.0, 7.2),
               ("HTML 表格", "read_html", 3.0, 1.0), ("Parquet / HDF5", "read_parquet", 0.6, 0.6)]
    for name, fn, x, y in sources:
        box = FancyBboxPatch((x, y - 0.45), 2.0, 0.95, boxstyle="round,pad=0.08",
                             fc="#DCFCE7", ec="#166534", lw=1.2)
        ax.add_patch(box)
        ax.text(x + 1.0, y, f"{name}\n{fn}()", ha="center", va="center", fontsize=9.5, color="#14532D")
        ax.annotate("", xy=(4.55, 4.0), xytext=(x + 2.05, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_GREEN,
                                    connectionstyle="arc3,rad=0.15"))

    outs = [("to_csv()", 8.6, 6.6, "CSV"), ("to_excel()", 9.4, 4.6, "Excel"),
            ("to_json()", 8.6, 2.6, "JSON"), ("to_sql()", 10.4, 5.6, "数据库"),
            ("to_parquet()", 10.4, 1.6, "Parquet")]
    for fn, x, y, name in outs:
        box = FancyBboxPatch((x - 0.15, y - 0.45), 2.0, 0.95, boxstyle="round,pad=0.08",
                             fc="#FEE2E2", ec="#991B1B", lw=1.2)
        ax.add_patch(box)
        ax.text(x + 0.85, y, f"{name}\n{fn}", ha="center", va="center", fontsize=9.5, color="#7F1D1D")
        ax.annotate("", xy=(x - 0.2, y), xytext=(7.45, 4.0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_RED,
                                    connectionstyle="arc3,rad=0.15"))
    ax.text(6.0, 0.15, "统一入口 read_xxx() ／ 统一出口 to_xxx()  ——  记住这一对，数据格式不再是障碍",
            ha="center", fontsize=11, color="#0F172A", fontweight="bold")
    save(fig, "03-io-sources.png")


# ============================================================
# 贯穿数据集：学生成绩表
# ============================================================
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
# 图 4：学生成绩表 head() 可视化
# ============================================================
def fig04_head_preview():
    df = make_students()
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.axis("off")
    show = df.head(5)
    tbl = ax.table(cellText=show.astype(object).where(pd.notna(show), "NaN").values,
                   colLabels=show.columns, cellLoc="center", loc="center",
                   colWidths=[0.13, 0.10, 0.08, 0.11, 0.09, 0.09, 0.10, 0.10])
    tbl.auto_set_font_size(False); tbl.set_fontsize(10.5); tbl.scale(1, 1.7)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1D4ED8"); cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#EFF6FF" if r % 2 else "white")
            if show.astype(object).values[r - 1][c] is np.nan or (isinstance(show.astype(object).values[r - 1][c], float) and pd.isna(show.astype(object).values[r - 1][c])):
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(color="#DC2626", fontweight="bold")
    ax.set_title("df.head(5)：前 5 行预览（红色单元格 = 缺失值 NaN）",
                 fontsize=12.5, fontweight="bold", color="#0F172A", pad=14)
    save(fig, "04-head-preview.png")


# ============================================================
# 图 5：loc 与 iloc 对照示意
# ============================================================
def fig05_loc_iloc():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, title, color in [(axes[0], "df.loc[3, '数学']  ——  按标签", C_GREEN),
                             (axes[1], "df.iloc[3, 4]  ——  按位置", C_AMBER)]:
        ax.set_xlim(0, 7); ax.set_ylim(0, 7); ax.axis("off")
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=color, pad=10)
        dfv = make_students().head(6)
        rows = list(dfv["学号"])
        cols = ["学号", "姓名", "性别", "班级", "数学"]
        colx = [1.4, 2.9, 4.0, 5.1, 6.2]
        for cx, name in zip(colx, cols):
            ax.text(cx, 6.3, name, ha="center", fontsize=10, fontweight="bold", color="#334155")
        for r, (_, row) in enumerate(dfv.iterrows()):
            y = 5.5 - r * 0.82
            ax.text(0.35, y, str(r), ha="center", va="center", fontsize=9.5, color=C_AMBER)
            for cx, name in zip(colx, cols):
                fc = "#FEF3C7" if (ax is axes[1] and r == 3 and name == "数学") else \
                     ("#DCFCE7" if (ax is axes[0] and rows[r] == "S2024004" and name == "数学") else "#F8FAFC")
                ax.add_patch(mpatches.Rectangle((cx - 0.55, y - 0.34), 1.1, 0.72,
                                                fc=fc, ec="#CBD5E1", lw=0.7))
                ax.text(cx, y, str(row[name]), ha="center", va="center", fontsize=8.6)
        if ax is axes[0]:
            ax.text(3.5, 0.35, "标签 3 → 第 4 行（学号 S2024004），行标签默认从 0 编号",
                    ha="center", fontsize=9.5, color="#166534")
        else:
            ax.text(3.5, 0.35, "位置 3 → 物理第 4 行，列位置 4 → 第 5 列（数学）",
                    ha="center", fontsize=9.5, color="#92400E")
    save(fig, "05-loc-iloc.png")


# ============================================================
# 图 6：布尔索引（mask）原理
# ============================================================
def fig06_bool_mask():
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.4))
    scores = np.array([85, 92, 78, 90, 66, 88])
    masks = scores >= 85
    names = ["王小明", "李小红", "张小刚", "刘小丽", "陈小强", "赵小芳"]

    axes[0].set_title("① 生成条件：df['数学'] >= 85  →  得到一串 True / False（掩码）",
                      fontsize=11, loc="left", fontweight="bold", color="#0F172A")
    for i, (n, s, m) in enumerate(zip(names, scores, masks)):
        fc = "#DCFCE7" if m else "#FEE2E2"
        axes[0].add_patch(mpatches.Rectangle((0.3 + i, 0.15), 0.92, 0.7, fc=fc, ec="#94A3B8"))
        axes[0].text(0.76 + i, 0.5, str(m), ha="center", va="center", fontsize=10.5,
                     color="#166534" if m else "#B91C1C", fontweight="bold")
    axes[0].set_xlim(0, 6.6); axes[0].set_ylim(0, 1); axes[0].axis("off")

    axes[1].set_title("② 掩码贴到原表：df[mask]  →  只保留 True 对应的行",
                      fontsize=11, loc="left", fontweight="bold", color="#0F172A")
    for i, (n, s, m) in enumerate(zip(names, scores, masks)):
        fc = "#BFDBFE" if m else "#F1F5F9"
        ec = "#2563EB" if m else "#CBD5E1"
        alpha = 1.0 if m else 0.45
        axes[1].add_patch(mpatches.Rectangle((0.3 + i, 0.15), 0.92, 0.7, fc=fc, ec=ec, alpha=alpha))
        axes[1].text(0.76 + i, 0.5, f"{n}\n{s}分", ha="center", va="center", fontsize=8.6,
                     color="#0F172A" if m else "#94A3B8")
    axes[1].set_xlim(0, 6.6); axes[1].set_ylim(0, 1); axes[1].axis("off")

    axes[2].set_title("③ 多条件组合：&（并且）、|（或者），每个条件必须加括号",
                      fontsize=11, loc="left", fontweight="bold", color="#0F172A")
    cond = (scores >= 85) & (scores < 95)
    labels = [f"{n}≥85:{m}" for n, m in zip(["小明", "小红", "小刚", "小丽", "小强", "小芳"], (scores >= 85))]
    for i, (lb, m) in enumerate(zip(labels, (scores >= 85))):
        axes[2].add_patch(mpatches.Rectangle((0.3 + i, 0.55), 0.92, 0.34,
                                             fc="#FEF9C3" if m else "#F1F5F9", ec="#94A3B8"))
        axes[2].text(0.76 + i, 0.72, lb, ha="center", va="center", fontsize=7.8)
    for i, m in enumerate((scores < 95)):
        axes[2].add_patch(mpatches.Rectangle((0.3 + i, 0.12), 0.92, 0.34,
                                             fc="#FEF9C3" if m else "#F1F5F9", ec="#94A3B8"))
        axes[2].text(0.76 + i, 0.29, f"<95:{m}", ha="center", va="center", fontsize=8)
    axes[2].set_xlim(0, 6.6); axes[2].set_ylim(0, 1); axes[2].axis("off")
    save(fig, "06-bool-mask.png")


# ============================================================
# 图 7：缺失值热力图
# ============================================================
def fig07_missing_heatmap():
    df = make_students()
    miss = df.isna().astype(int)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    cmap = mcolors = plt.matplotlib.colors.ListedColormap(["#F8FAFC", "#EF4444"])
    ax.imshow(miss.T, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(df))); ax.set_xticklabels(df["姓名"], fontsize=9.5)
    ax.set_yticks(range(len(df.columns))); ax.set_yticklabels(df.columns, fontsize=10)
    ax.set_title("df.isna() 热力图：红色 = 缺失，白色 = 完整（共 3 处缺失）",
                 fontsize=12, fontweight="bold", color="#0F172A", pad=12)
    for i in range(len(df.columns)):
        for j in range(len(df)):
            if miss.iloc[j, i]:
                ax.text(j, i, "NaN", ha="center", va="center", fontsize=9,
                        color="white", fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(df), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(df.columns), 1), minor=True)
    ax.grid(which="minor", color="#E2E8F0", lw=0.6)
    ax.tick_params(which="minor", length=0)
    save(fig, "07-missing-heatmap.png")


# ============================================================
# 图 8：四种填充策略对比
# ============================================================
def fig08_fill_strategies():
    np.random.seed(42)
    raw = pd.Series([72, 78, np.nan, 85, np.nan, 91, 88, np.nan, 95, 90, 86, np.nan, 79, 84])
    idx = np.arange(len(raw))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True, sharey=True)
    known = raw.dropna()
    mean_v = known.mean()
    fills = [
        ("① 常量填充：fillna(0)　最粗暴，慎用", raw.fillna(0), "#DC2626"),
        ("② 均值填充：fillna(mean)　最常用", raw.fillna(round(mean_v, 1)), "#2563EB"),
        ("③ 前向填充：ffill()　适合时间序列", raw.ffill(), "#10B981"),
        ("④ 插值填充：interpolate()　线性内插最平滑", raw.interpolate(), "#8B5CF6"),
    ]
    for ax, (title, filled, color) in zip(axes.flat, fills):
        ax.plot(idx, raw, "o", color="#94A3B8", ms=7, label="原始数据（含缺失）")
        gaps = idx[raw.isna()]
        ax.plot(gaps, filled[gaps], "s", color=color, ms=10, label="填充值")
        ax.plot(idx, filled, "-", color=color, lw=1.6, alpha=0.6)
        ax.set_title(title, fontsize=11, color=color, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(alpha=0.3); ax.set_ylim(0, 105)
        ax.set_xticks(idx); ax.set_xticklabels(idx, fontsize=8)
    fig.suptitle("同一份含缺失的成绩序列，四种 fillna 策略的效果对比",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    save(fig, "08-fill-strategies.png")


# ============================================================
# 图 9：groupby = split-apply-combine
# ============================================================
def fig09_groupby_mechanism():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    ax.set_title("groupby 的三步曲：拆分 Split → 应用 Apply → 合并 Combine",
                 fontsize=13, fontweight="bold", color="#0F172A", pad=8)

    rows = [("男", 85), ("女", 92), ("男", 78), ("女", 90), ("男", 66), ("女", 88)]
    ax.text(0.9, 5.55, "原始数据（按性别分组求平均）", fontsize=10, color=C_GRAY, ha="center")
    for i, (g, v) in enumerate(rows):
        fc = "#DBEAFE" if g == "男" else "#FCE7F3"
        ec = "#2563EB" if g == "男" else "#DB2777"
        ax.add_patch(mpatches.Rectangle((0.3 + (i % 3) * 1.15, 3.4 - (i // 3) * 0.95),
                                        1.05, 0.82, fc=fc, ec=ec, lw=1))
        ax.text(0.82 + (i % 3) * 1.15, 3.81 - (i // 3) * 0.95, f"{g}\n{v}分",
                ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(4.55, 2.9), xytext=(3.9, 2.9),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C_GRAY))

    ax.text(5.85, 5.55, "① Split：按“性别”拆成两组", fontsize=10, color=C_GRAY, ha="center")
    ax.add_patch(mpatches.Rectangle((4.6, 3.4), 2.5, 1.75, fc="#DBEAFE", ec="#2563EB", lw=1.2))
    ax.text(5.85, 4.27, "男组\n85, 78, 66", ha="center", va="center", fontsize=10, color="#1E3A8A")
    ax.add_patch(mpatches.Rectangle((4.6, 1.3), 2.5, 1.75, fc="#FCE7F3", ec="#DB2777", lw=1.2))
    ax.text(5.85, 2.17, "女组\n92, 90, 88", ha="center", va="center", fontsize=10, color="#9D174D")

    ax.annotate("", xy=(7.95, 2.9), xytext=(7.25, 2.9),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C_GRAY))
    ax.text(9.35, 5.55, "② Apply：各组求均值 mean()", fontsize=10, color=C_GRAY, ha="center")
    ax.add_patch(mpatches.Rectangle((8.0, 3.4), 2.7, 1.75, fc="#EFF6FF", ec="#2563EB", lw=1.2))
    ax.text(9.35, 4.27, "男 → 76.3", ha="center", va="center", fontsize=10.5, color="#1E3A8A", fontweight="bold")
    ax.add_patch(mpatches.Rectangle((8.0, 1.3), 2.7, 1.75, fc="#FDF2F8", ec="#DB2777", lw=1.2))
    ax.text(9.35, 2.17, "女 → 90.0", ha="center", va="center", fontsize=10.5, color="#9D174D", fontweight="bold")

    ax.annotate("", xy=(11.15, 2.9), xytext=(10.85, 2.9),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C_GRAY))
    ax.text(11.55, 2.9, "③\nCombine\n合并成\n一张小表", ha="center", va="center",
            fontsize=9.5, color="#0F172A", fontweight="bold")
    ax.text(6.0, 0.25, "一行代码：df.groupby('性别')['数学'].mean()　背后却是这套清晰的流水线",
            ha="center", fontsize=11, color="#0F172A", fontweight="bold")
    save(fig, "09-groupby-mechanism.png")


# ============================================================
# 图 10：groupby 聚合结果柱状图
# ============================================================
def fig10_groupby_bar():
    df = make_students()
    g = df.groupby("班级")[["数学", "英语", "Python"]].mean().round(1)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(g.columns)); w = 0.32
    colors = [C_BLUE, C_AMBER, C_GREEN]
    for i, cls in enumerate(g.index):
        ax.bar(x + (i - 0.5) * w, g.loc[cls], w, label=cls, color=colors[i], alpha=0.88,
               edgecolor="white")
        for xi, v in zip(x + (i - 0.5) * w, g.loc[cls]):
            ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(g.columns, fontsize=12)
    ax.set_ylabel("平均分（分）", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_title("df.groupby('班级')[[...]].mean()　——  两个班级三科平均分对比",
                 fontsize=12.5, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "10-groupby-bar.png")


if __name__ == "__main__":
    fig01_ecosystem()
    fig02_structure()
    fig03_io()
    fig04_head_preview()
    fig05_loc_iloc()
    fig06_bool_mask()
    fig07_missing_heatmap()
    fig08_fill_strategies()
    fig09_groupby_mechanism()
    fig10_groupby_bar()
    print("第一批 10 张图完成")
