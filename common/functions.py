# coding: utf-8
import numpy as np


def identity_function(x):
    """
    恒等函数

    :param x:
    :return:
    """
    return x


def step_function(x):
    """
    阶跃函数

    :param x:
    :return:
    """
    return np.array(x > 0, dtype=int)


def sigmoid(x):
    """
    激活函数
    非互斥，一个样本可以同时属于多个类

    :param x:
    :return:
    """
    return 1 / (1 + np.exp(-x))


def sigmoid_grad(x):
    return (1.0 - sigmoid(x)) * sigmoid(x)


def relu(x):
    """
    线性修正单元

    :param x:
    :return:
    """
    return np.maximum(0, x)


def relu_grad(x):
    grad = np.zeros_like(x)
    grad[x >= 0] = 1
    return grad


def softmax(x):
    """
    激活函数
    互斥，一个样本只能属于一个正确的类别

    :param x:
    :return:
    """
    x = x - np.max(x, axis=-1, keepdims=True)  # オーバーフロー対策
    return np.exp(x) / np.sum(np.exp(x), axis=-1, keepdims=True)


def sum_squared_error(y, t):
    """
    损失函数-均方误差
    :param y:
    :param t:
    :return:
    """
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy_error(y, t):
    """
    损失函数-交叉熵误差(mini-batch版)

    :param y:
    :param t:
    :return:
    """
    # 如果是数组，提升维度到二维。目的是让后续的批量计算逻辑（针对二维矩阵）可以直接复用
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    # 横向扫描，找出每行中最大值（即数字 1）所在的索引下标
    if t.size == y.size:
        t = t.argmax(axis=1)

    # 样本总数
    batch_size = y.shape[0]

    """
    核心目的：只把正确答案对应的预测概率抽出来
    
    y[np.arange(batch_size), t] (高级花式索引)：
    1.假设 batch_size = 3，np.arange(3) 会生成一维数组 [0, 1, 2]（代表第 0、1、2 个样本），本质是行索引
    2.假设经过前面转换后的真实标签 t = [2, 0, 1]（代表第 0 个样本正确答案是类别 2，第 1 个是类别 0……），本质是列索引
    3.那么 y[[0, 1, 2], [2, 0, 1]] 就会精准抽出：第 0 行第 2 列、第 1 行第 0 列、第 2 行第 1 列的预测概率（行，列）
    """
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size


def softmax_loss(X, t):
    y = softmax(X)
    return cross_entropy_error(y, t)
