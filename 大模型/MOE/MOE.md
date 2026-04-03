Softmax后传：寻找Top-K的光滑近似 https://spaces.ac.cn/archives/10373
- Softmax是Top-1的光滑近似，作者用迭代法使用softmax构造了一个Top-K的光滑近似。
```输入为x，初始化p(0)为全0向量；
执行x=x−min(x)（保证所有元素非负）

对于i=1,2,…,k，执行：
     y=(1−p(i−1))⊗x;
     p(i)=p(i−1)+softmax(y);

返回p(k)。
```
-解释：p作为初始概率全0，第一次使用softmax做top-1的近似，最大值的位置概率最大，更新p。下一步迭代使用1-p(i-1)有将上一轮的top-1设置为最小，然后选择top-2的意思。反复K次就是对top-k的近似

# 负载均衡

防止MOE的负载不均衡很重要，不要等效参数变少而且浪费计算资源。主要的方法是引入Aux Loss。MOE的基本形式：
$$y=\sum_{i \in argtop_k \rho} \rho_i e_i$$
传统的MOE，$\rho$是一个概率分布，$e_i = v_i$是一个FFN的输出。但是作者的推导提出$\rho$可以是预测的Expert的模长，e可以是预测的Expert的方向。$\rho$没有归一化需求。

将上面$\rho$归一化为p=[$p_1,p_2,...p_n$]以及top-k版本f=[$f_1,f_2,...f_n$]，其中
$$p_i = \frac{\rho_i}{\sum_{i=1}^{n}\rho_i}, f_i = \begin{cases}
1/k, & i\in argtop_k  \\
0, & i \notin argtop_k
\end{cases}$$
对P=E[p],F=E[f]对所有token的p和f求期望，那么F就是各个expert的平均负载。为了让负载均衡可以用如下AuxLoss：$L_{aux}=\frac{1}{2}FP=\sum_{i=1}^{n}F_iP_i$
接下来作者通过推导证明上式确实为一个合适的负载均衡的loss。

理想的负载为Q=[1/n,...,1/n],一个合理的AuxLoss的设计为$L_{aux}=\frac{1}{2}||F-Q||^2 = \frac{1}{2}\sum_{i}(F_i - \frac{1}{n})^2$，但是由于$F_i$不可导所以使用STE，$P_i$作为$F_i$的一个光滑可导的逼近。公式如下:
$$L_{aux}=\frac{1}{2}||P+sg(F-P)-\frac{1}{n}||^2$$
$$\nabla L_{aux}=\nabla_{\theta}(\sum_{i=1}^{n}F_iP_i)$$
上面证明了这是一个在梯度上等价的形式，但是作为Loss它的最小是不是F=P时取到。

使用熵的相反数来构建一般形式的Loss：
$$L_{aux}=\sum_{i=1}^{n}(P_i + sg[F_i-P_i])log(P_i+sg[F_i-P_i])$$

## DeepSeek提出的Loss Free的负载均衡方案

---

## Markdown 中的 LaTeX 公式语法（速查）

行内公式用 `$...$`，块级公式用 `$$...$$`。

### 1) 行内 / 块级


行内：softmax：$\mathrm{softmax}(x)_i=\frac{e^{x_i}}{\sum_j e^{x_j}}$。

块级：
$$
\mathrm{softmax}(x)_i=\frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}
$$


### 2) 上下标 / 分数 / 根号


$x_i,\; x^{(t)},\; p^{(k)}$
$\frac{a}{b},\; \sqrt{x},\; \sqrt[n]{x}$


### 3) 求和 / argmax


$$
\sum_{i=1}^{n} x_i,\qquad \arg\max_i x_i
$$


### 4) 常用符号（希腊字母 / 集合）


$\alpha,\beta,\gamma,\Delta,\nabla$
$\le,\ge,\neq,\approx$
$\mathbb{R},\; \mathcal{L}$


### 5) 分段函数（cases）


$$
f(x)=
\begin{cases}
x, & x\ge 0 \\
0, & x<0
\end{cases}
$$


### 6) 多行对齐（aligned）


$$
\begin{aligned}
y &= Wx + b \\
p^{(i)} &= p^{(i-1)} + \mathrm{softmax}\big((1-p^{(i-1)})\odot x\big)
\end{aligned}
$$


### 7) 矩阵


$$
A=\begin{bmatrix}
1 & 2 \\
3 & 4
\end{bmatrix}
$$


### 8) 小坑：下划线与文字


不要在公式外写 x_i（会触发 Markdown 斜体），要写 $x_i$。
公式里的普通文字用 $\text{Aux Loss}$ 或 $\mathrm{softmax}$。
