import numpy as np


def mean_square_error(y, t):
    """
    均方误差
    :param y:
    :param t:
    :return:
    """
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy_error(y, t):
    """
    交叉熵误差
    增强版参考 `functions.py#cross_entropy_error`

    delta说明：
    当出现np.log(0)时，np.log(0)会变为负无限大的-inf，这样一来就会导致后续计算无法进行。作为保护性对策，添加一个微小值可以防止负无限大的发生

    :param y:
    :param t:
    :return:
    """
    delta = 1e-7
    return -np.sum(t * np.log(y + delta))


def test_mean_square_error():
    # 设 2 为正确解
    t = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    # 预测准：概率最高（0.6）的标签是2
    y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]
    print(mean_square_error(np.array(y), np.array(t)))  # 0.09750000000000003

    # 预测不准：概率最高（0.9）的标签是3
    y = [0.1, 0.05, 0.1, 0.0, 0.05, 0.1, 0.0, 0.6, 0.0, 0.0]
    print(mean_square_error(np.array(y), np.array(t)))  # 0.5975


def test_cross_entropy_error():
    # 设 2 是正确解
    t = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    # 预测准：概率最高（0.6）的标签是2
    y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]
    print(cross_entropy_error(np.array(y), np.array(t)))  # 0.510825457099338

    # 预测不准：概率最高（0.9）的标签是3
    y = [0.1, 0.05, 0.1, 0.0, 0.05, 0.1, 0.0, 0.6, 0.0, 0.0]
    print(cross_entropy_error(np.array(y), np.array(t)))  # 2.302584092994546


def _main():
    # test_mean_square_error()
    test_cross_entropy_error()


if __name__ == '__main__':
    _main()
