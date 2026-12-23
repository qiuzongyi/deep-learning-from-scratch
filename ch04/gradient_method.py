# coding: utf-8
import matplotlib.pylab as plt
import numpy as np

from ch04.numerical_diff import numerical_diff
from gradient_2d import numerical_gradient


def gradient_descent(f, init_x, lr=0.01, step_num=100):
    """
    梯度下降法
    :param f: 目标函数
    :param init_x: 初始值
    :param lr: 学习率
    :param step_num: 迭代次数
    :return:
    """
    x = init_x
    x_history = []

    for i in range(step_num):
        x_history.append(x.copy())

        grad = numerical_gradient(f, x)
        x -= lr * grad

    return x, np.array(x_history)


def function_2(x):
    """
    2个未知数
    f(x0, x1) = x0^2 + x1^2

    :param x:
    :return:
    """
    # return np.sum(x ** 2)
    return x[0] ** 2 + x[1] ** 2


def test_gradient_descent():
    init_x = np.array([-3.0, 4.0])

    lr = 0.1
    step_num = 20
    x, x_history = gradient_descent(function_2, init_x, lr=lr, step_num=step_num)

    plt.plot([-5, 5], [0, 0], '--b')
    plt.plot([0, 0], [-5, 5], '--b')
    plt.plot(x_history[:, 0], x_history[:, 1], 'o')

    plt.xlim(-3.5, 3.5)
    plt.ylim(-4.5, 4.5)
    plt.xlabel("X0")
    plt.ylabel("X1")
    plt.show()


def test_function_2():
    x0_grid = np.linspace(-3, 3, 100)  # x 轴 100个点
    x1_grid = np.linspace(-3, 3, 100)  # y轴100个点

    # 生成2个矩阵，方便 NumPy 计算
    X0, X1 = np.meshgrid(x0_grid, x1_grid)

    # 计算对应的 Z 轴（函数值）高度数据
    Z = function_2([X0, X1])

    # 2D 绘图
    # plt.contourf(X0, X1, Z)
    # plt.axis('scaled')
    # plt.colorbar()
    # plt.show()

    # 3D 绘图
    # 创建一块宽10英寸、高8英寸的新画布
    fig = plt.figure(figsize=(10, 8))
    # 坐标轴，在画布中添加一个子图
    # 111表示 1行1列中的第1个子图，指定该子图使用 3D 空间坐标系
    ax = fig.add_subplot(111, projection='3d')

    # 绘制 3D 表面图
    # cmap='viridis' 设置色彩渐变（碗底深蓝，碗口金黄）
    # edgecolor='none': 隐藏网格线，使曲面看起来更平滑自然
    # alpha=0.9: 设置曲面的透明度为 0.9（1.0为完全不透明），让底部的等高线隐约可见
    surf = ax.plot_surface(X0, X1, Z, cmap='viridis', edgecolor='none', alpha=0.9)

    # 在底部投影绘制等高线（展示同心圆特征）
    # zdir='z': 指定投影方向。'z' 意味着沿着 Z 轴垂直向下投影
    # offset=0: 将等高线固定投影在 z = 0 的平面上（即碗底对应的那个水平面）
    # alpha=0.5: 设置投影等高线的透明度为 0.5，使其淡化，不抢走 3D 曲面的焦点
    ax.contour(X0, X1, Z, zdir='z', offset=0, cmap='viridis', alpha=0.5)

    # 设置坐标轴标签和图表标题
    ax.set_xlabel('$x_0$', fontsize=12)
    ax.set_ylabel('$x_1$', fontsize=12)
    ax.set_zlabel('$f(x_0, x_1)$', fontsize=12)
    ax.set_title('Graph of $f(x_0, x_1) = x_0^2 + x_1^2$', fontsize=14)

    # 添加颜色条，用以显示高度数值
    # shrink=0.5: 将颜色条的高度等比例缩小为原来的 0.5 倍，使其与 3D 图形高度更协调
    # aspect=10: 颜色条的纵横比（长宽比）设为 10，数值越小颜色条越粗，数值越大越细长
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)

    # 调整初始视角（elevation 仰角，azimuth 方位角）
    # elev=25: 仰角（Elevation），即视线与水平面的夹角为 25 度（从上往下看）
    # azim=-45: 方位角（Azimuth），即绕 Z 轴旋转的角度。-45 度能看到曲面的侧前方
    ax.view_init(elev=25, azim=-45)
    # 显示图像
    plt.show()


def function_2_partial_derivative_x0(x0):
    """
    对x0求偏导数
    :param x0:
    :return:
    """
    return x0 * x0 + 4.0 ** 2.0


def function_2_partial_derivative_x1(x1):
    """
    对x1求偏导数
    :param x0:
    :return:
    """
    return 3.0 ** 2.0 + x1 * x1


def test_function_2_partial_derivative():
    """
    求(3, 4)这个点的偏导数
    :return:
    """
    print(function_2_partial_derivative_x0)  # <function function_partial_derivative_x0 at 0x000001F17BA56B80>
    print(numerical_diff(function_2_partial_derivative_x0, 3))  # 6.00000000000378
    print(numerical_diff(function_2_partial_derivative_x1, 4))  # 7.999999999999119


def _main():
    # test_function_2()
    # test_function_2_partial_derivative()
    test_gradient_descent()


if __name__ == "__main__":
    _main()
