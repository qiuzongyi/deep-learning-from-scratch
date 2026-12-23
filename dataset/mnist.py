# coding: utf-8
try:
    import urllib.request
except ImportError:
    raise ImportError('You should use Python 3.x')
import os.path
import gzip
import pickle
import os
import numpy as np

"""
机器学习领域最经典的手写数字识别数据集

便利的Python脚本mnist.py，该脚本支持从下载MNIST数据集到将这些数据转换成NumPy数组等处理（mnist.py在dataset目录下）
使用mnist.py中的load_mnist()函数，就可以按下述方式轻松读入MNIST数据

pickle：序列化与反序列化
"""
# url_base = 'http://yann.lecun.com/exdb/mnist/'
url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'  # mirror site

key_file = {
    'train_img': 'train-images-idx3-ubyte.gz',
    'train_label': 'train-labels-idx1-ubyte.gz',
    'test_img': 't10k-images-idx3-ubyte.gz',
    'test_label': 't10k-labels-idx1-ubyte.gz'
}

dataset_dir = os.path.dirname(os.path.abspath(__file__))  # C:\VsCode\deep-learning-from-scratch\dataset
# print(f"DATASET_DIR:{dataset_dir}")

save_file = dataset_dir + "/mnist.pkl"

# 数据集说明
train_num = 60000
test_num = 10000
img_dim = (1, 28, 28)

img_size = 784  # 28行 x 28列


def _download(file_name):
    """
    下载文件
    :param file_name:
    :return:
    """
    file_path = dataset_dir + "/" + file_name

    if os.path.exists(file_path):
        return

    print("Downloading " + file_name + " ... ")
    headers = {"User-Agent": "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:47.0) Gecko/20100101 Firefox/47.0"}
    request = urllib.request.Request(url_base + file_name, headers=headers)
    response = urllib.request.urlopen(request).read()
    with open(file_path, mode='wb') as f:
        f.write(response)
    print("Done")


def download_mnist():
    for v in key_file.values():
        _download(v)


def _load_label(file_name):
    """
    加载标签
    :param file_name:
    :return:
    """
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    with gzip.open(file_path, 'rb') as f:
        """
        offset=8
        1.魔数（Magic Number，4字节）
        2.标签总数（4字节）
        """
        labels = np.frombuffer(f.read(), np.uint8, offset=8)  #

    print("Done")

    return labels


def _load_img(file_name):
    """
    加载数据
    :param file_name:
    :return:
    """
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    with gzip.open(file_path, 'rb') as f:
        """
        读取二进制流转换为数组
        跳过16字节的文件头，将剩下的二进制像素全部读入 0 - 255 的一维数组

        说明：
        1.f.read() 返回的是 bytes 对象
        2.np.uint8 指定数据类型为 8 位无符号整数（Unsigned Integer 8-bit）。它的取值范围是 0 - 255
        3.offset=16 文件元数据，称为File Header（文件头），包含以下
            3.1魔数（Magic Number，4字节）
            3.2图像总数（4字节）
            3.3每幅图像的行数（4字节）
            3.4每幅图像的列数（4字节）
        跳过这16个字节之后，剩下的才是纯粹的像素数据
        """
        data = np.frombuffer(f.read(), np.uint8, offset=16)

    """
    压平（Flatten）
    这种方法把一张 28x28 的二维图片，“拆”成了一行 784 个连续的像素点
    """
    data = data.reshape(-1, img_size)
    print("Done")

    return data


def _convert_numpy():
    dataset = {}
    dataset['train_img'] = _load_img(key_file['train_img'])
    dataset['train_label'] = _load_label(key_file['train_label'])
    dataset['test_img'] = _load_img(key_file['test_img'])
    dataset['test_label'] = _load_label(key_file['test_label'])

    return dataset


def init_mnist():
    download_mnist()  # 下载数据集

    dataset = _convert_numpy()  # 将二进制数据流转换成Python能处理矩阵数组
    print("Creating pickle file ...")
    with open(save_file, 'wb') as f:
        pickle.dump(dataset, f, -1)  # 序列化对象
    print("Done!")


def _change_one_hot_label(X):
    """
    独热编码
    :param X: 传入的一维标签数组（例如形状为 (60000,) 的数组，里面的值是 0~9 的数字）
    :return: 转换后的二维矩阵
    """
    # 创建一个形状为 (X的长度, 10) 的全零矩阵
    # 每一行代表一个样本。10列代表数字 0 到 9 的分布
    T = np.zeros((X.size, 10))
    for idx, row in enumerate(T):
        # X[idx] 取出样本中真实标签值，比如是5
        # row[X[idx]] = 1 将row[5]=1，即样本命中的是5
        row[X[idx]] = 1

    return T


def load_mnist(normalize=True, flatten=True, one_hot_label=False):
    """MNISTデータセットの読み込み
    加载数据集

    Parameters
    ----------
    normalize（归一化） : 设置是否将输入图像正规化为0.0～1.0的值。
        如果将该参数设置为False，则输入图像的像素会保持原来的0～255
    目的：避免输入值过大导致训练时梯度爆炸，使模型收敛更快、更稳定。

    one_hot_label（独热编码） : 设置是否将标签保存为one hot表示（one-hot representation）。one-hot表示是仅正确解标签为1，其余皆为0的数组，就像[0,0,1,0,0,0,0,0,0,0]这样
        当one_hot_label为False时，只是像7、2这样简单保存正确解标签
        当one_hot_label为True时，标签则保存为one-hot表示

    flatten（展平）:设置是否展开输入图像（变成一维数组）。
        如果将该参数设置为False，则输入图像为1 × 28 × 28的三维数组；
        若设置为True，则输入图像会保存为由784个元素构成的一维数组

    Returns
    -------
    文件不存在，则下载数据集
    """
    if not os.path.exists(save_file):
        init_mnist()

    # 反序列化，用只需读入保存在本地的文件（pickle 文件）即可
    with open(save_file, 'rb') as f:
        dataset = pickle.load(f)  # 反序列化

    # 归一化
    if normalize:
        for key in ('train_img', 'test_img'):
            # 将原本是 0~255 的整型（uint8）转换为 32位浮点型（float32）
            dataset[key] = dataset[key].astype(np.float32)
            # 将所有像素值除以 255.0，使数据范围缩放到 [0.0, 1.0] 之间
            dataset[key] /= 255.0

    if one_hot_label:
        dataset['train_label'] = _change_one_hot_label(dataset['train_label'])
        dataset['test_label'] = _change_one_hot_label(dataset['test_label'])

    if not flatten:
        # 如果是false（即不展平，保持空间结构）
        for key in ('train_img', 'test_img'):
            """
            -1 代表自动计算样本数（如 60000）。将其重塑为 (样本数, 通道数, 高, 宽)
            MNIST 是黑白单通道图片，高宽各 28 像素，所以是 (-1, 1, 28, 28)
            """
            dataset[key] = dataset[key].reshape(-1, 1, 28, 28)

    # 返回一个大元组，里面包含两个元组
    return (dataset['train_img'], dataset['train_label']), (dataset['test_img'], dataset['test_label'])


if __name__ == '__main__':
    init_mnist()
