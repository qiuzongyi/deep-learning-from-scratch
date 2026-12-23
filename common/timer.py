import time
from contextlib import contextmanager


@contextmanager
def timer(name="代码块"):
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    print(f"[{name}] 运行时间: {end - start:.6f} 秒")


def _main():
    with timer("大型矩阵计算"):
        result = sum(i * i for i in range(10000000))

    with timer("网络请求模拟"):
        time.sleep(0.5)


if __name__ == '__main__':
    _main()
