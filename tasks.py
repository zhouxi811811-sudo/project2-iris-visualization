"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A:用等高线填充图绘制预测标签的区域（背景的决策边界），用散点图绘制实际测量的标签（真实的数据点），设置坐标轴的单位
       # 三种颜色依次对应类别 0、1、2。
    class_cmap = ListedColormap(["#4477AA", "#EEAA33", "#228833"])
    levels = [-0.5, 0.5, 1.5, 2.5]
    class_norm = BoundaryNorm(levels, class_cmap.N)#把数值映射到颜色区间

    # 绘制背景决策区域；半透明填色让真实散点更容易看清。
    ax.contourf(
        xx,
        yy,
        region, #每个位置的预测类别
        levels=levels, #类别的分界区间
        cmap=class_cmap, #颜色表
        norm=class_norm, #数值与颜色的对应规则
        alpha=0.25, #背景透明度
    )
    # 绘制真实数据点
    points = ax.scatter(
        X[:, 0], #取出所有花朵的第一个特征
        X[:, 1],
        c=y, #根据花朵的真实类别决定散点颜色
        cmap=class_cmap,
        norm=class_norm,
        edgecolors="black", #给散点添加黑色边框
        s=35, #设置散点大小
        zorder=2, #让散点显示在背景上层
    )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted regions and observed flowers")

    handles, _ = points.legend_elements() #从散点对象中生成图例标记
    ax.legend(
        handles,
        ["setosa", "versicolor", "virginica"],
        title="Observed species",
    )

    # 两个分类器使用完全相同的显示范围。
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.对每个类别的预测概率
     for k, ax in enumerate(axes):
        class_probability = probabilities[..., k] #取出第k个类别在二维网格上的概率
       
         #绘制概率热力图，将颜色范围统一为0-1
        image = ax.contourf(
            xx,
            yy,
            class_probability,
            levels=[0, 0.1, 0.2, 0.3, 0.4, 0.5,
                    0.6, 0.7, 0.8, 0.9, 1.0],
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        ax.set_title(f"P({class_names[k]})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")

        colorbar = ax.figure.colorbar(image, ax=ax) #添加颜色条
        colorbar.set_label("Predicted probability")
    


# Task #2, slides 50–52 — binary decision plane 三维线性决策边界的可视化
def plot_boundary_3d(ax, model, X, y):
     # TODO C: observed points + linear binary 0.5 boundary plane.
     # The supplied binary model is fitted in raw feature units.
    """绘制两类真实花朵，以及 P(virginica)=0.5 的决策平面。

    X 的三列依次为：
    萼片宽度、花瓣长度、花瓣宽度，单位均为 cm。
    模型使用原始厘米数据训练，因此这里不进行标准化。
    """

    # 1. 读取模型参数。
    # 决策边界满足：w2*x2 + w3*x3 + w4*x4 + b = 0。
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    assert np.isfinite([w2, w3, w4, b]).all(), "模型参数存在无效值"
    assert not np.isclose(w4, 0), "不能用接近零的 w4 解出花瓣宽度"

    # 2. 在萼片宽度和花瓣长度方向建立网格。
    x2_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
    x3_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
    x2_grid, x3_grid = np.meshgrid(x2_values, x3_values)

    # 解出每个网格位置对应的花瓣宽度。
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    # 3. 检查计算出的平面是否满足两类概率均为 0.5。
    boundary_points = np.column_stack([
        x2_grid.ravel(),
        x3_grid.ravel(),
        x4_grid.ravel(),
    ]) # ravel把二维数组展开为一维，column——stack把三个一维数组按列拼接起来

    boundary_probabilities = model.predict_proba(boundary_points) 

    assert np.isfinite(boundary_probabilities).all(), "边界概率存在无效值"
    assert np.allclose(
        boundary_probabilities, 
        0.5, 
        atol=1e-8
    ), "计算出的平面不满足两类概率均为 0.5"

    print("3D boundary probability check passed")

    # 4. 只展示花瓣宽度观测范围附近的平面，避免图被过度拉伸。
    z_min = X[:, 2].min() - 0.2
    z_max = X[:, 2].max() + 0.2

    visible = (x4_grid >= z_min) & (x4_grid <= z_max)
    surface_z = np.where(visible, x4_grid, np.nan)

    #绘制决策平面
    ax.plot_surface(
        x2_grid, #X坐标
        x3_grid, #Y坐标
        surface_z, #Z坐标
        color="gray",
        alpha=0.3,
        linewidth=0,
    )

    # 5. 按真实类别绘制花朵，颜色与二维分类图保持一致。
    for label, name, color in [
        (1, "versicolor", "#EEAA33"),
        (2, "virginica", "#228833"),
    ]:
        mask = y == label

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            label=name,
            edgecolors="black",
            s=35,
        )

    # 6. 标注特征、单位和图例，并设置观察角度。
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Gray plane: P(virginica) = 0.5")
    ax.set_zlim(z_min, z_max)
    ax.legend()
    ax.view_init(elev=20, azim=-55)
   

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.

    """用三维网格点的颜色展示 P(virginica)。

    小点是人为选取的模型输入；空心标记是真实花朵。
    特征顺序为：萼片宽度、花瓣长度、花瓣宽度，单位均为 cm。
    """

    # 1. 沿三个特征方向选取坐标，组合为三维网格。
    x2_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4_values = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)

    x2_grid, x3_grid, x4_grid = np.meshgrid(
        x2_values, x3_values, x4_values, indexing="ij"#按照输入数组的顺序组织网格维度
    )

    probes = np.column_stack([
        x2_grid.ravel(),
        x3_grid.ravel(),
        x4_grid.ravel(),
    ])

    # 2. 查询概率，并检查输出是否满足基本概率条件。
    probabilities = model.predict_proba(probes)

    assert np.isfinite(probabilities).all(), "三维概率存在无效值"
    assert (
        (probabilities >= 0) & (probabilities <= 1)
    ).all(), "三维概率超出 0~1"
    assert np.allclose(
        probabilities.sum(axis=1), 1
    ), "两类概率之和不为 1"

    # 根据类别顺序定位 virginica（类别编号 2）所在的概率列。
    virginica_column = np.flatnonzero(model.classes_ == 2).item()
    p_virginica = probabilities[:, virginica_column]

    print("3D probability checks passed:", probabilities.shape)

    # 3. 网格位置表示输入，颜色表示 virginica 的预测概率。
    points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,#散点颜色由预测概率决定
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=8,
        alpha=1,
        depthshade=False,
    )

    colorbar = ax.figure.colorbar(
        points, ax=ax, shrink=0.65, pad=0.12
    )#添加颜色条
    colorbar.set_label("P(virginica)")

    # 4. 用较大的空心标记叠加真实花朵。让真实花朵与密集的概率网格点有区别
    for label, name, color, marker in [
        (1, "versicolor", "#EEAA33", "o"),
        (2, "virginica", "#228833", "^"),
    ]:
        mask = y == label

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            facecolors="none",
            edgecolors=color,
            marker=marker,
            s=55,
            linewidths=1.2,
            depthshade=False,
            label=f"Observed {name}",
        )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Probability probes: P(virginica)")
    ax.legend(loc="upper left")
    ax.view_init(elev=20, azim=-55)

# Task #4：叠加三维决策平面与概率网格，展示边界两侧的概率变化。
def plot_boundary_probability_overlay(ax, model, X, y):
    """扩展：同时显示概率网格、真实花朵和 0.5 决策平面。"""

    # 复用 Task 3：先画概率网格、真实花朵、颜色条和图例。
    plot_probability_3d(ax, model, X, y)

    # 使用同一个模型计算 0.5 决策平面。
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    assert not np.isclose(w4, 0), "不能用接近零的 w4 解出平面"

    x2_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
    x3_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
    x2_grid, x3_grid = np.meshgrid(x2_values, x3_values)

    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    # 与 Task 2 使用相同的花瓣宽度展示范围。
    z_min = X[:, 2].min() - 0.2
    z_max = X[:, 2].max() + 0.2
    visible = (x4_grid >= z_min) & (x4_grid <= z_max)
    surface_z = np.where(visible, x4_grid, np.nan)

    ax.plot_surface(
        x2_grid,
        x3_grid,
        surface_z,
        color="gray",
        alpha=0.2,
        linewidth=0,
    )

    ax.set_zlim(z_min, z_max)
    ax.set_title(
        "Boundary and probability overlay\n"
        "Gray plane: P(virginica) = 0.5"
    )
