import numpy as np

from dataset.mnist import load_mnist


def test_mini_batch():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)
    print(x_train.shape)  # (60000, 784)
    print(t_train.shape)  # (60000, 784)

    print(x_train.ndim)  # 2
    print(x_train.size)  # 60000 * 784 = 47040000

    #
    train_size = x_train.shape[0]
    batch_size = 10

    """
    从指定的数字中【随机】选择想要的数字
    从 (0 - train_size) 包含头不包含尾，也即 0 - 59999 中挑选 batch_size 个
    """
    batch_mask = np.random.choice(train_size, batch_size)

    # 返回的是一个一维数组，得到一个包含被选数据的索引的数组
    print(batch_mask)  # [19915 58446 44352  5303 26119 23664 45219 20139  9637 16581]

    # 取出 mini_batch
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    print(x_batch.shape)  # (10, 784)
    print(t_batch.shape)  # (10, 10)


def _main():
    test_mini_batch()


if __name__ == '__main__':
    _main()
