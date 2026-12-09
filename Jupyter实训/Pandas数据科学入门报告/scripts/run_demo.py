# -*- coding: utf-8 -*-
"""按报告章节顺序真实运行全部演示代码，捕获真实输出。"""
import numpy as np
import pandas as pd
import os, time, io

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "scripts")

SEC = "=" * 72


def sec(title):
    print(f"\n{SEC}\n>>> {title}\n{SEC}")


# ============ 第 1 章 环境验证 ============
sec("1.3 环境验证")
print("import pandas as pd")
print("print(pd.__version__)   # 输出：")
print(pd.__version__)

# ============ 第 2 章 核心结构 ============
sec("2.1 创建 Series")
code = '''scores = pd.Series([85, 92, 78, 90, 66],
                   index=["小明", "小红", "小刚", "小丽", "小强"],
                   name="数学成绩")
print(scores)'''
print(code)
scores = pd.Series([85, 92, 78, 90, 66],
                   index=["小明", "小红", "小刚", "小丽", "小强"],
                   name="数学成绩")
print(scores)

sec("2.1 Series 属性与索引访问")
code = '''print(scores.values)        # 底层 NumPy 数组
print(scores.dtype)         # 数据类型
print(scores["小红"])        # 按标签取值
print(scores[1:4])          # 按位置切片（左闭右开）'''
print(code)
print(scores.values)
print(scores.dtype)
print(scores["小红"])
print(scores[1:4])

sec("2.2 从字典创建 DataFrame")
code = '''stu_dict = {
    "姓名": ["王小明", "李小红", "张小刚", "刘小丽", "陈小强"],
    "性别": ["男", "女", "男", "女", "男"],
    "班级": ["AI2401"] * 5,
    "数学": [85, 92, 78, 90, 66],
    "英语": [88, 95, 82, 84, 70],
    "Python": [92, 89, 85, 91, 74],
}
df = pd.DataFrame(stu_dict)
print(df)'''
print(code)
df = pd.DataFrame({
    "姓名": ["王小明", "李小红", "张小刚", "刘小丽", "陈小强"],
    "性别": ["男", "女", "男", "女", "男"],
    "班级": ["AI2401"] * 5,
    "数学": [85, 92, 78, 90, 66],
    "英语": [88, 95, 82, 84, 70],
    "Python": [92, 89, 85, 91, 74],
})
print(df)

sec("2.2 DataFrame 核心属性")
code = '''print(df.shape)      # (行数, 列数)
print(df.columns.tolist())   # 列名列表
print(df.index.tolist())     # 行索引
print(df.dtypes)     # 每列的数据类型'''
print(code)
print(df.shape)
print(df.columns.tolist())
print(df.index.tolist())
print(df.dtypes)

sec("2.3 Index：行标签的独特之处")
code = '''s = pd.Series([10, 20, 30], index=["a", "b", "c"])
print(s[["c", "a"]])     # 标签可以任意顺序取
print(s.reindex(["c", "b", "a", "d"]))   # d 不存在 → NaN'''
print(code)
s = pd.Series([10, 20, 30], index=["a", "b", "c"])
print(s[["c", "a"]])
print(s.reindex(["c", "b", "a", "d"]))

# ============ 第 3 章 数据 IO ============
sec("3.2 写出与读回 CSV（完整往返）")
code = '''df.to_csv("students.csv", index=False, encoding="utf-8-sig")
df2 = pd.read_csv("students.csv")
print(df2.head(3))'''
print(code)
csv_path = os.path.join(DATA, "students.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
df2 = pd.read_csv(csv_path)
print(df2.head(3))

sec("3.2 read_csv 常用参数")
code = '''df3 = pd.read_csv("students.csv",
                  index_col="姓名",        # 指定姓名列作为行索引
                  usecols=["姓名", "数学", "Python"],  # 只读 3 列
                  nrows=4)                 # 只读前 4 行
print(df3)'''
print(code)
df3 = pd.read_csv(csv_path, index_col="姓名",
                  usecols=["姓名", "数学", "Python"], nrows=4)
print(df3)

sec("3.2 JSON 读写（实跑）")
code = '''df.to_json("students.json", orient="records", force_ascii=False)
dfj = pd.read_json("students.json")
print(dfj.shape)   # 读回后形状一致
print(dfj.head(2))'''
print(code)
json_path = os.path.join(DATA, "students.json")
df.to_json(json_path, orient="records", force_ascii=False)
dfj = pd.read_json(json_path)
print(dfj.shape)
print(dfj.head(2))

sec("3.2 Parquet 读写（列式存储，实跑）")
code = '''df.to_parquet("students.parquet", index=False)
dfp = pd.read_parquet("students.parquet")
print(dfp["数学"].mean())   # 数据完好'''
print(code)
pq_path = os.path.join(DATA, "students.parquet")
df.to_parquet(pq_path, index=False)
dfp = pd.read_parquet(pq_path)
print(dfp["数学"].mean())

# ============ 第 4 章 Inspection ============
sec("4 认识贯穿数据集（含缺失值的 10 人成绩单）")
students = pd.DataFrame({
    "学号": ["S2024001", "S2024002", "S2024003", "S2024004", "S2024005",
            "S2024006", "S2024007", "S2024008", "S2024009", "S2024010"],
    "姓名": ["王小明", "李小红", "张小刚", "刘小丽", "陈小强",
            "赵小芳", "孙小杰", "周小婷", "吴小浩", "郑小雪"],
    "性别": ["男", "女", "男", "女", "男", "女", "男", "女", "男", "女"],
    "班级": ["AI2401"] * 5 + ["AI2402"] * 5,
    "数学": [85, 92, 78, 90, 66, 88, 94, 82, 75, 96],
    "英语": [88, 95, 82, 84, 70, 91, 86, 93, 68, 98],
    "Python": [92, 89, 85, 91, 74, 95, 90, 88, 80, 97],
    "出勤率": [0.95, 1.00, np.nan, 0.92, 0.88, 0.97, 1.00, np.nan, 0.90, 0.98],
})
students.loc[[2, 4], ["数学", "英语"]] = students.loc[[2, 4], ["数学", "英语"]].astype(float)
students.loc[4, "Python"] = np.nan
code = '''print(students.head())   # 前 5 行'''
print(code)
print(students.head())

sec("4 shape / info / describe")
code = '''print(students.shape)
students.info()'''
print(code)
print(students.shape)
students.info()

sec("4 describe 数值列统计摘要")
code = '''print(students[["数学", "英语", "Python", "出勤率"]].describe().round(2))'''
print(code)
print(students[["数学", "英语", "Python", "出勤率"]].describe().round(2))

# ============ 第 5 章 数据选择 ============
sec("5.1 列选择")
code = '''print(students["数学"])            # 单列 → Series
print(students[["姓名", "数学"]].head(3))   # 多列 → DataFrame（双层中括号）'''
print(code)
print(students["数学"])
print(students[["姓名", "数学"]].head(3))

sec("5.2 loc：按标签选行")
code = '''dfx = students.set_index("学号")    # 把学号设为行索引
print(dfx.loc["S2024003"])
print(dfx.loc["S2024001": "S2024003", ["姓名", "数学"]])  # 标签切片：两端都包含'''
print(code)
dfx = students.set_index("学号")
print(dfx.loc["S2024003"])
print(dfx.loc["S2024001":"S2024003", ["姓名", "数学"]])

sec("5.3 iloc：按位置选行")
code = '''print(students.iloc[0])           # 第 1 行
print(students.iloc[2, 4])        # 第 3 行、第 5 列（数学）
print(students.iloc[1:4, 1:5])    # 行 2~4、列 2~5'''
print(code)
print(students.iloc[0])
print(students.iloc[2, 4])
print(students.iloc[1:4, 1:5])

sec("5.4 布尔索引：条件筛选")
code = '''high = students[students["数学"] >= 85]
print(high[["姓名", "班级", "数学"]])'''
print(code)
high = students[students["数学"] >= 85]
print(high[["姓名", "班级", "数学"]])

sec("5.4 多条件组合（& 与 |）")
code = '''cond = (students["班级"] == "AI2401") & (students["Python"] >= 85)
print(students.loc[cond, ["姓名", "班级", "Python"]])'''
print(code)
cond = (students["班级"] == "AI2401") & (students["Python"] >= 85)
print(students.loc[cond, ["姓名", "班级", "Python"]])

sec("5.5 isin 与 query")
code = '''print(students[students["姓名"].isin(["李小红", "郑小雪"])][["姓名", "数学"]])
print(students.query("数学 > 80 and 出勤率 > 0.9")[["姓名", "数学", "出勤率"]])'''
print(code)
print(students[students["姓名"].isin(["李小红", "郑小雪"])][["姓名", "数学"]])
print(students.query("数学 > 80 and 出勤率 > 0.9")[["姓名", "数学", "出勤率"]])

# ============ 第 6 章 数据清洗 ============
sec("6.1 缺失检测")
code = '''print(students.isna().sum())        # 每列缺失数
print(students.isna().sum().sum())  # 全表缺失总数'''
print(code)
print(students.isna().sum())
print(students.isna().sum().sum())

sec("6.1 dropna 与 fillna")
code = '''clean = students.dropna()                      # 任何列有缺失就删行
print("删行后剩：", clean.shape[0], "人")
filled = students.copy()
filled["Python"] = filled["Python"].fillna(filled["Python"].mean())
print(filled.loc[[4], ["姓名", "Python"]])      # 陈小强的 Python 被均值填充'''
print(code)
clean = students.dropna()
print("删行后剩：", clean.shape[0], "人")
filled = students.copy()
filled["Python"] = filled["Python"].fillna(filled["Python"].mean())
print(filled.loc[[4], ["姓名", "Python"]])

sec("6.1 出勤率缺失：ffill / interpolate 对比")
code = '''att = students["出勤率"]
print(att.interpolate().round(3).iloc[[2, 7]])   # 线性插值结果'''
print(code)
att = students["出勤率"]
print(att.interpolate().round(3).iloc[[2, 7]])

sec("6.2 重复值检测与删除")
code = '''dup = pd.concat([students.head(3), students.head(3)], ignore_index=True)
print(dup.duplicated().sum())    # 3 行重复
print(dup.drop_duplicates().shape)   # 删除后形状'''
print(code)
dup = pd.concat([students.head(3), students.head(3)], ignore_index=True)
print(dup.duplicated().sum())
print(dup.drop_duplicates().shape)

sec("6.3 astype 类型转换")
code = '''stu = students.dropna().copy()
stu["学号"] = stu["学号"].str.replace("S", "", regex=False)
stu["学号"] = stu["学号"].astype("int64")       # '2024001' → 2024001
print(stu["学号"].dtype, stu["学号"].iloc[0])'''
print(code)
stu = students.dropna().copy()
stu["学号"] = stu["学号"].str.replace("S", "", regex=False)
stu["学号"] = stu["学号"].astype("int64")
print(stu["学号"].dtype, stu["学号"].iloc[0])

sec("6.4 str 字符串访问器")
code = '''s = pd.Series(["王小明", "李小红", "张小刚"])
print(s.str[0])            # 取姓氏
print(s.str.len())         # 姓名长度
print(s.str.contains("小")) # 是否包含“小”'''
print(code)
s = pd.Series(["王小明", "李小红", "张小刚"])
print(s.str[0])
print(s.str.len())
print(s.str.contains("小"))

# ============ 第 7 章 变换与统计 ============
sec("7.1 新增列（向量化）")
code = '''stu = students.copy()
stu["总分"] = stu[["数学", "英语", "Python"]].sum(axis=1)
stu["平均分"] = stu["总分"] / 3
stu["评级"] = np.where(stu["平均分"] >= 90, "优秀",
              np.where(stu["平均分"] >= 80, "良好", "合格"))
print(stu[["姓名", "总分", "平均分", "评级"]].round(1))'''
print(code)
stu = students.copy()
stu["总分"] = stu[["数学", "英语", "Python"]].sum(axis=1)
stu["平均分"] = stu["总分"] / 3
stu["评级"] = np.where(stu["平均分"] >= 90, "优秀",
              np.where(stu["平均分"] >= 80, "良好", "合格"))
print(stu[["姓名", "总分", "平均分", "评级"]].round(1))

sec("7.2 map：字典映射新列")
code = '''stu["班主任"] = stu["班级"].map({"AI2401": "张老师", "AI2402": "李老师"})
print(stu[["姓名", "班级", "班主任"]].head(3))'''
print(code)
stu["班主任"] = stu["班级"].map({"AI2401": "张老师", "AI2402": "李老师"})
print(stu[["姓名", "班级", "班主任"]].head(3))

sec("7.3 sort_values 排序")
code = '''rank = stu.sort_values("平均分", ascending=False)
print(rank[["姓名", "平均分"]].round(1).head(3))   # 前三名'''
print(code)
rank = stu.sort_values("平均分", ascending=False)
print(rank[["姓名", "平均分"]].round(1).head(3))

sec("7.4 groupby 单聚合")
code = '''print(stu.groupby("班级")["数学"].mean().round(1))'''
print(code)
print(stu.groupby("班级")["数学"].mean().round(1))

sec("7.4 groupby + agg 多重聚合")
code = '''stat = stu.groupby("班级").agg(
    人数=("姓名", "count"),
    数学均分=("数学", "mean"),
    英语最高=("英语", "max"),
    Python最低=("Python", "min"),
).round(1)
print(stat)'''
print(code)
stat = stu.groupby("班级").agg(
    人数=("姓名", "count"),
    数学均分=("数学", "mean"),
    英语最高=("英语", "max"),
    Python最低=("Python", "min"),
).round(1)
print(stat)

sec("7.5 pivot_table 透视表")
code = '''pt = stu.pivot_table(index="班级", columns="性别",
                     values="数学", aggfunc="mean")
print(pt.round(1))'''
print(code)
pt = stu.pivot_table(index="班级", columns="性别", values="数学", aggfunc="mean")
print(pt.round(1))

sec("7.5 crosstab 交叉计数 + value_counts")
code = '''print(pd.crosstab(stu["班级"], stu["性别"]))
print(stu["评级"].value_counts())'''
print(code)
print(pd.crosstab(stu["班级"], stu["性别"]))
print(stu["评级"].value_counts())

# ============ 第 8 章 可视化（代码展示，图已渲染） ============
sec("8 可视化核心代码（对应 images 图表）")
code = '''stu.groupby("班级")[["数学", "英语", "Python"]].mean().plot.bar()   # 图 10
stu.hist(figsize=(10, 6))                                            # 图 14
print(stu[["数学", "英语", "Python", "出勤率"]].corr().round(2))      # 图 13 的数据'''
print(code)
print(stu[["数学", "英语", "Python", "出勤率"]].corr().round(2))

# ============ 第 9 章 时间序列 ============
sec("9.1 datetime 转换与 date_range")
code = '''dates = pd.date_range("2026-09-01", periods=60, freq="D")
np.random.seed(7)
sales = pd.Series(np.random.randint(80, 220, 60).cumsum() // 3 + 100,
                  index=dates, name="销量")
print(sales.head(3))
print(sales.index.day_name().unique())   # 自动识别星期'''
print(code)
dates = pd.date_range("2026-09-01", periods=60, freq="D")
np.random.seed(7)
sales = pd.Series(np.random.randint(80, 220, 60).cumsum() // 3 + 100,
                  index=dates, name="销量")
print(sales.head(3))
print(sales.index.day_name().unique())

sec("9.2 resample 重采样（日 → 周）")
code = '''weekly = sales.resample("W").sum()
print(weekly.head(4))'''
print(code)
weekly = sales.resample("W").sum()
print(weekly.head(4))

sec("9.3 rolling 滚动窗口")
code = '''roll = sales.rolling(7).mean()
print(roll.iloc[[6, 13, 20]].round(1))   # 第 7/14/21 天的 7 日均线值'''
print(code)
roll = sales.rolling(7).mean()
print(roll.iloc[[6, 13, 20]].round(1))

# ============ 第 10 章 性能 ============
sec("10.1 dtype 内存优化（真实测得）")
n = 1_000_000
np.random.seed(1)
df_big = pd.DataFrame({
    "城市": np.random.choice(["北京", "上海", "广州", "深圳", "杭州"], n),
    "销量": np.random.randint(1, 500, n),
    "金额": np.random.uniform(10, 5000, n),
})
code = '''mb = df_big.memory_usage(deep=True).sum() / 1024**2
df_opt = df_big.assign(城市=df_big["城市"].astype("category"),
                       销量=df_big["销量"].astype("int32"),
                       金额=df_big["金额"].astype("float32"))
ma = df_opt.memory_usage(deep=True).sum() / 1024**2
print(f"优化前 {mb:.1f} MB → 优化后 {ma:.1f} MB，压缩 {mb/ma:.1f} 倍")'''
print(code)
mb = df_big.memory_usage(deep=True).sum() / 1024**2
df_opt = df_big.assign(城市=df_big["城市"].astype("category"),
                       销量=df_big["销量"].astype("int32"),
                       金额=df_big["金额"].astype("float32"))
ma = df_opt.memory_usage(deep=True).sum() / 1024**2
print(f"优化前 {mb:.1f} MB → 优化后 {ma:.1f} MB，压缩 {mb/ma:.1f} 倍")

sec("10.2 向量化 vs 循环（真实计时）")
n = 5_000_000
np.random.seed(2)
s = pd.Series(np.random.uniform(1, 100, n))
t0 = time.perf_counter()
total = 0.0
for v in s:
    total += v * 2 + 1
t_loop = time.perf_counter() - t0
t0 = time.perf_counter()
out = s * 2 + 1
t_vec = time.perf_counter() - t0
code = '''for v in s:          # 写法一：Python 循环
    total += v * 2 + 1

out = s * 2 + 1      # 写法二：向量化'''
print(code)
print(f"Python 循环耗时：{t_loop * 1000:.1f} ms")
print(f"向量化耗时：　　{t_vec * 1000:.1f} ms")
print(f"加速比：{t_loop / t_vec:.0f} 倍")

# ============ 第 11 章 综合实战 ============
sec("11.1 生成/读取订单数据")
sys_path = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location("gen_charts2", os.path.join(sys_path, "gen_charts2.py"))
g2 = importlib.util.module_from_spec(spec)
import sys as _sys
_sys.modules["gen_charts2"] = g2
# 阻止 import 时执行绘图
_orig = g2.__dict__.get("__name__")
spec.loader.exec_module(g2)
orders = g2.make_orders()
orders.to_csv(os.path.join(DATA, "orders.csv"), index=False, encoding="utf-8-sig")
code = '''orders = pd.read_csv("orders.csv", parse_dates=["订单日期"])
print(orders.shape)
print(orders.head(3))'''
print(code)
print("orders.shape:", orders.shape)
print(orders.head(3))

sec("11.2 清洗：处理缺失金额")
code = '''print("清洗前：", orders.shape, "缺失金额：", orders["金额"].isna().sum())
orders = orders.dropna(subset=["金额"])
print("清洗后：", orders.shape)'''
print(code)
print("清洗前：", orders.shape, "缺失金额：", orders["金额"].isna().sum())
orders = orders.dropna(subset=["金额"])
print("清洗后：", orders.shape)

sec("11.3 特征工程：月份与客单价")
code = '''orders["月份"] = orders["订单日期"].dt.to_period("M").astype(str)
orders["客单价"] = (orders["金额"] / orders["数量"]).round(1)
print(orders[["订单日期", "品类", "金额", "数量", "客单价"]].head(3))'''
print(code)
orders["月份"] = orders["订单日期"].dt.to_period("M").astype(str)
orders["客单价"] = (orders["金额"] / orders["数量"]).round(1)
print(orders[["订单日期", "品类", "金额", "数量", "客单价"]].head(3))

sec("11.4 月度销售额")
code = '''monthly = orders.groupby("月份")["金额"].sum().round(0)
print(monthly)'''
print(code)
monthly = orders.groupby("月份")["金额"].sum().round(0)
print(monthly)

sec("11.5 品类分析（透视表）")
code = '''cat = orders.pivot_table(index="品类", values="金额",
                         aggfunc=["sum", "mean", "count"]).round(1)
print(cat.sort_values(("sum", "金额"), ascending=False))'''
print(code)
cat = orders.pivot_table(index="品类", values="金额", aggfunc=["sum", "mean", "count"]).round(1)
print(cat.sort_values(("sum", "金额"), ascending=False))

sec("11.6 城市分析 + 高客单订单筛选")
code = '''print(orders["城市"].value_counts())
vip = orders.query("客单价 > 2500")
print("高客单订单数：", len(vip), " 平均客单价：", vip["客单价"].mean().round(0))'''
print(code)
print(orders["城市"].value_counts())
vip = orders.query("客单价 > 2500")
print("高客单订单数：", len(vip), " 平均客单价：", vip["客单价"].mean().round(0))

print("\n\nALL DEMOS DONE")
