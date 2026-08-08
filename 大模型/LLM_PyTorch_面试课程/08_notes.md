1.1
链式法则如何作用于计算图；
前向传播把多个Tensor运算连接成计算图。反向传播将上游节点的梯度乘以当前节点的导数作为梯度传给输入节点。一条路径上梯度按照链式法则相乘，如果一个变量通过多条路径影响loss，各路径产生的梯度需要相加。

参数梯度与输入梯度为什么都需要计算；
因为反向传播需要计算参数的梯度来更新参数，还要为前面一层提供输出的梯度才能为前面一层计算梯度

梯度累加、叶子张量、requires_grad、detach()；
梯度累加是每次backward（）会将梯度加到叶子张量的。grad，而不是覆盖。因此每轮训练前都需要optimizer.zero_grad()。利用这个累加机制每个batch分为若干个micro batch，每个micro batch的梯度累加得到整个batch的梯度。不过正常累加给的loss是micro_batch loss的1/K(假设一个batch有K个micro batch，因为每个model output得到的loss是这个micro batch的loss的平均值，如果不除以K则累加的是每个micro batch的平均梯度的合，为了保证是整个batch的平均梯度，在传入loss的时候就进行1/K是的累积的梯度对应的就是batch的平均loss的梯度)
叶子张量是由用户直接创建、而不是由另一个被autograd跟踪的运算产生的张量。模型参数通常是requires_grad=True的叶子张量，因此反向传播后梯度会累积到参数的.grad
requires_grad是指需要让autograd跟踪与该张量相关的运算，以便反向传播计算梯度。
detach()是作用于tensor，返回一个与原tensor共享底层数据，但从当前计算图中断开新tensor。之后基于该tensor的运算不会把梯度回传给原来的上游计算。由于二者共享存储，对 detached Tensor 的原地修改可能影响原 Tensor；若需要独立副本，应使用 detach().clone()

in-place 操作为何可能破坏 backward 所需的中间值；
反向的时候经常需要原tensor的值，这个时候in-place操作会导致梯度错误。比如y = x^2， dy/dx = x，这个梯度依赖x的值，这个时候如果使用x.add_(1)的操作会导致y.backward()的时候x的值是错误的。

no_grad()，inference_mode(), eval()分别控制什么？
eval只是调整模型的dropout（关闭）和batchnorm（使用训练期间确定的统计量），no_grad()临时停止记录计算图，减少验证/推理时的显存和计算开销，但是不改变模型的训练和评估状态，inference_mode()比较激进常与eval使用，仅用于纯推理。


项目追问：出现 NaN 时如何判断来自 forward activation、loss scaling、gradient、optimizer state 还是通信？
不知道


1.2
SGD、Momentum、Adam/AdamW 的更新逻辑；
SGD的更新逻辑是每个batch的loss计算梯度，然后theta = theta - lr * gradient;
momentum就是维护梯度的指数移动平均，用历史惯性减少震荡并加速方向一致的更新
Adam就是AdamW去掉weight decay
AdamW是根据梯度计算一个动量，对梯度的平方计算一个动量。mt = beta1 * m(t-1) + (1-beta1) * g(t)
vt = beta2 * v(t-1) + (1-beta2) * g(t)^2
theta(t+1) = （1 - η*lambda）theta(t) - η*(m'(t)/(sqrt(v'(t))+epsilon))，为了消除初始值为0而导致的向0偏向，所以需要对m(t)和v(t)进行修正。

AdamW 为什么将 weight decay 与自适应梯度更新解耦；
weight decay有点类似传统机器学习的正则，应该接耦合

learning rate、warmup、cosine decay、gradient clipping
learning rate是学习率；warmup指学习率的warmup，从小到大逐渐增加到一个指定的peak lr；cosine decay是按照cosine的方式衰减学习率；gradient clipping是做gradient的裁剪防止gradient太大导致学习不稳定。

梯度累积的等价条件是不是（micro batch loss）/（num of microbatch)

optimizer state的显存开销
参考AdamW需要需要保存m(t)和v(t)^2,是参数量的两倍，如果FP32保存的则参数也是FP32则显存是参数显存的2倍，如果参数是BF16则显存是参数显存的4倍。

Xavier和Kaiming初始化使用的激活假设
二者的目标都是避免深层网络中激活值或梯度的尺度逐层爆炸或消失。
Xavier（Glorot）主要假设激活函数近似线性或使用tanh，不像ReLU一样将一半输入置零。它在保持前向激活和反向梯度尺度之间折中：
Var(W) = 2 / (fan_in + fan_out)
正态分布形式：W ~ N(0, 2 / (fan_in + fan_out))
均匀分布形式：W ~ U(-sqrt(6 / (fan_in + fan_out)), sqrt(6 / (fan_in + fan_out)))
Kaiming（He）主要针对ReLU或Leaky ReLU。ReLU会将负半轴置零，使输出二阶矩约减半，因此需要将权重方差扩大一倍进行补偿。
ReLU且使用fan_in模式时：Var(W) = 2 / fan_in
正态分布形式：W ~ N(0, 2 / fan_in)
均匀分布形式：W ~ U(-sqrt(6 / fan_in), sqrt(6 / fan_in))
Leaky ReLU负半轴斜率为a时：Var(W) = 2 / ((1 + a^2) * fan_in)
fan_in模式主要保持前向激活尺度，fan_out模式主要保持反向梯度尺度。常用记忆：Xavier看输入和输出两边，Kaiming补偿ReLU丢掉的一半信号。

LayerNorm、RMSNorm、BatchNorm统计维度与训练/推理行为
LayerNorm是对dim=-1做归一化适合NLP问题，还有一个scale参数和一个bias参数，需要（x-mu）/std归一化，不过我没有想过训练与推理行为的差异。训练时scale和bias更新，推理时固定scale和bias；
RMSNorm也是对dim=-1做操作，区别是是有scale，没有bias。归一化分母是rms。训练时scale更新推理时scale不动
BatchNorm是对一个batch内的dim=-2进行归一化，需要计算（x-mu）/std进行归一化。mu和std都是跨batch的移动平均值。

Pre-Norm和Post-Norm的梯度路径：
y = x + 