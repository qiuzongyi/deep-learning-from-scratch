---
# AOP

# Al在电商下的应用可以在哪些地方发力，怎么做

# 项目的harness分层怎么做的

# 请设计任务的状态机

要求支持重复请求、失败重试、人工确认和最终审计。建议状态:PENDING、RUNNING、WAITING_ APPROVAL、 SUCCEEDED、FAILED,CANCELLED.

# 如何设计长时间运行agent

# 多agent架构和单agent多skill架构的区别，分别适合什么

# Agent 队列如何做背压、优先级与公平性

---
# Token 预算如何计算和分配

# 一条可诊断 Agent Trace 应包含什么，链路追踪服务怎么搭建

基于 OpenTelemetry GenAI 语义规范的 trace 数据

L6.提供商专属约定（OpenAI, Anthropic...）
L5.指标（operation.duration延迟, token.usages消耗）
L4.事件与内容捕获（operation.details, evaluation.result, 三种隐私模式）
L3.MCP语义约定（tools/call, mcp.session.id, W3C trace传播）
L2.Agent与工作流Spans（create_agent/invoke_agent/execute_tool）
L1.客户端Spans（chat/embeddings/retrievals）

https://greptime.cn/blogs/2026-05-09-opentelemetry-genai-semantic-conventions


# 怎么做的效果评测

---


# 哪个机制最能降低大模型“幻觉”？
RAG


# 提示词注入（Prompt Injection）属于什么风险，应在哪几层防护？



# 生产级 Agent 意图识别链怎样设计

# Skill discovery 应怎样做，如何选择正确skill

# agent运行时上下文组装器负责什么

# 上下文怎么压缩的，怎么防止关键约束丢失


# 写prompt有什么经验

# 输出json本身不稳定，这里怎么解决的

# 怎么做 KV Cache

# 什么是上下文前缀，为什么稳定内容要放在前面

# 复杂表格和跨页表怎样重建、切块与引用，怎么优化召回chunk



---
# kafka/clickhouse选型考量

# kafka如何处理消息重复和保证消息不丢失的

# 如何用 Redis 实现限流、配额、幂等

# 对clickhouse的理解、它的特性

---
# 算法
## 手撕：接雨水


---

# 机器学习是如何自动更新参数的？

机器学习中，参数（权重 W 和偏置 b）的自动更新遵循以下经典公式： W_new = W_old - n x Gradient

- W_old: 当前的参数值
- Gradient（梯度）：误差对参数的导数，指明了误差增长最快的方向
- η（学习率/Learning Rate）：控制每次更新的步伐大小
- -（负号）：因为要减少误差，所以必须沿着梯度的反方向移动。

每一轮（Epoch）的参数自动更新都包含以下闭环步骤：

## 1. 前向传播 (Forward Propagation)

* **核心动作**：模型读入训练数据。
* **具体过程**：数据经过每一层人工神经元的矩阵乘法计算和激活函数处理。
* **最终结果**：网络在输出层产生一个当前的预测值（Prediction）。

## 2. 计算损失 (Loss Computation)

* **核心动作**：将预测值与真实标签（Label）进行对比。
* **具体过程**：将数据注入指定的损失函数（Loss Function，如均方误差 MSE、交叉熵 Cross-Entropy）。
* **最终结果**：计算出一个具体的标量数值，用于量化模型当前预测的“犯错程度”。

## 3. 反向传播 (Backpropagation)

* **核心动作**：利用微积分中的 **链式法则 (Chain Rule)** 传递误差。
* **具体过程**：从输出层开始，自后向前计算损失函数对网络中每一个权重（W）和偏置（b）的偏导数。
* **最终结果**：计算出每个参数的 **梯度 (Gradient)**，即每个参数对最终预测错误的“责任大小”。

## 4. 优化器更新 (Optimizer Update)

* **核心动作**：根据梯度微调参数。
* **具体过程**：优化器（如 SGD、Adam）接收到梯度后，严格执行更新公式：W_new = W_old - n x Gradient
* **最终结果**：所有参数完成微调，使模型在下一次面对相同数据时，犯错的概率降低。

```python
loss.backward()  # 1. 自动计算所有参数的梯度
optimizer.step()  # 2. 自动根据更新公式修改参数值
optimizer.zero_grad()  # 3. 清空梯度，准备下一轮计算
```
