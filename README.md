ゼロから作る Deep Learning
==========================


[<img src="https://raw.githubusercontent.com/oreilly-japan/deep-learning-from-scratch/images/deep-learning-from-scratch.png" width="200px">](https://www.oreilly.co.jp/books/9784873117584/)

書籍『[ゼロから作る Deep Learning](http://www.oreilly.co.jp/books/9784873117584/)』 (オライリー・ジャパン発行)
のサポートサイトです。本書籍で使用するソースコードがまとめられています。

## ファイル構成

| フォルダ名 | 説明                                                                                                               |
|:-----------|:-------------------------------------------------------------------------------------------------------------------|
| 第一部分   | 工具准备                                                                                                           |
| ch01       | 第1章：Python与NumPy、Matplotlib基础语法及环境准备源码                                                             |
| 第二部分   | 模型结构构建。从最简单的神经元（感知机）过渡到多层神经网络，学会网络如何“起步”和“向前计算”。                       |
| ch02       | 第2章：单层与多层感知机（AND/OR/XOR逻辑电路）实现源码                                                              |
| ch03       | 第3章：前向传播神经网络、激活函数（Sigmoid/Softmax）及MNIST手写数字推理源码                                        |
| 第三部分   | 核心训练算法。真正进入机器学习的灵魂——通过误差、梯度和反向传播让参数“自动更新”，并掌握让训练更稳、更快的工程技巧。 |
| ch04       | 第4章：神经网络的学习、损失函数（均方误差/交叉熵）及数值微分求梯度源码                                             |
| ch05       | 第5章：基于计算图与微积分链式法则的误差反向传播法（Backpropagation）高效实现源码                                   |
| ch06       | 第6章：学习技巧优化器（SGD/Adam）、权重初始化、Batch Norm及正则化（Dropout）源码                                   |
| 第四部分   | 现代深度学习应用。从通用网络走向现代最主流的图像识别架构（CNN），并窥探更深、更复杂的工业级 AI 领域。              |
| ch07       | 第7章：卷积神经网络（CNN）中卷积层、池化层的前向与反向传播完整实现源码                                             |
| ch08       | 第8章：多层加深网络、经典架构（VGG）及深度学习应用案例分析源码                                                     |
| common     | 共通で使用するソースコード                                                                                         |
| dataset    | データセット用のソースコード                                                                                       |

## Pythonと外部ライブラリ

ソースコードを実行するには、下記のソフトウェアが必要です。

* Python 3.x
* NumPy
* Matplotlib

※Pythonのバージョンは、3系を利用します。

## 実行方法

各章のフォルダへ移動して、Pythonコマンドを実行します。

```
$ cd ch01
$ python man.py

$ cd ../ch05
$ python train_nueralnet.py
```

## クラウドサービスでの実行

本書のコードは次の表にあるボタンをクリックすることで、AWSの無料の計算環境である[Amazon SageMaker Studio Lab](https://studiolab.sagemaker.aws/)
上に実行できます (事前に[メールアドレスによる登録](https://studiolab.sagemaker.aws/requestAccount)が必要です)。SageMaker
Studio Labの使い方は[こちら](https://github.com/aws-sagemaker-jp/awesome-studio-lab-jp/blob/main/README_usage.md)
をご覧ください。[Amazon SageMaker Studio Lab Community](https://github.com/aws-studiolab-jp/awesome-studio-lab-jp)
で最新情報が取得できます。

| フォルダ名 | Amazon SageMaker Studio Lab                                                                                                                                                                                 
|:-----------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ch01       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch01.ipynb)   |
| ch02       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch02.ipynb)   |
| ch03       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch03.ipynb)   |
| ch04       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch04.ipynb)   |
| ch05       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch05.ipynb)   |
| ch06       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch06.ipynb)   |
| ch07       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch07.ipynb)   |
| ch08       | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/ch08.ipynb)   |
| common     | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/oreilly-japan/deep-learning-from-scratch/blob/master/notebooks/common.ipynb) |

## ライセンス

本リポジトリのソースコードは[MITライセンス](http://www.opensource.org/licenses/MIT)です。 商用・非商用問わず、自由にご利用ください。

## 正誤表

本書の正誤情報は以下のページで公開しています。

https://github.com/oreilly-japan/deep-learning-from-scratch/wiki/errata

本ページに掲載されていない誤植など間違いを見つけた方は、[japan@oreilly.co.jp](<mailto:japan@oreilly.co.jp>)までお知らせください。

