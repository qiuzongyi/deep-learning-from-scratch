import numpy as np


def numerical_diff0(f, x):
    """
    数値微分-近似微分
    求导

    缺点：
    1.因为想把尽可能小的值赋给 h（可以话，想让h无限接近0），所以h使用了10e-50（有50个连续的0的“0.00 ... 1”）这个微小值。
    但是，这样反而产生了【舍入误差（rounding error）】

    2.计算的导数对应的是(x + h)和x之间的斜率，为了减小这个误差，我们可以计算函数f在(x + h)和(x − h)之间的差分
    因为这种计算方法以x为中心，计算它左右两边的差分，所以也称为中心差分（而(x + h)和x之间的差分称为【前向差分】）

    :param f:
    :param x:
    :return:
    """
    h = 10e-50  # 即 \(10 \times 10^{-50}\)
    return (f(x + h) - f(x)) / h


def numerical_diff(f, x):
    """
    数値微分-真微分
    求导

    :param f:
    :param x:
    :return:
    """
    h = 1e-4  # \(1 \times 10^{-4}\) = 0.0001
    return (f(x + h) - f(x - h)) / (2 * h)


def test_rounding_error():
    """
    所谓舍入误差，是指因省略小数的精细部分的数值（比如，小数点第8位以后的数值）而造成最终的计算结果上的误差
    比如使用 float32 bit 就变成了 0.0
    :return:
    """
    print(np.float32(10e-50))  # 0.0


def test_numerical_diff():
    print(numerical_diff(lambda x: x ** 2, 2))  # 4.000000000004


def function(x):
    """
    2个未知数
    f(x0, x1) = x0^2 + x1^2

    :param x:
    :return:
    """
    # return np.sum(x ** 2)
    return x[0] ** 2 + x[1] ** 2


def _main():
    # test_rounding_error()
    test_numerical_diff()


if __name__ == '__main__':
    _main()
