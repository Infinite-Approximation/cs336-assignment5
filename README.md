这是我的CS336 Assignment5作业仓库。请评判性的看待里面的写法，有问题可以和我一起讨论。

# **1 Assignment Overview**

# **2 Reasoning with Language Models**

## MATH数据集下载

```sh
pip install -U huggingface-hub

huggingface-cli download qwedsacf/competition_math \
  --repo-type dataset \
  --local-dir ./data/MATH \
  --local-dir-use-symlinks False
```

# 3 Measuring Zero-Shot MATH Performance

## 3.2 Zero-shot MATH Baseline

**Problem (math_baseline)**

(b) 绝大多数（超过80%）的生成结果存在**格式问题**，说明基础模型 Qwen 2.5 Math 1.5B 在零样本（zero-shot）情况下难以遵循复杂的指令格式（r1_zero prompt）。

| (1) 格式正确且答案正确 | **125**  | 2.5%      |
| ---------------------- | -------- | --------- |
| (2) 格式正确但答案错误 | **738**  | 14.8%     |
| (3) 格式错误           | **4137** | **82.7%** |


(c) Qwen 2.5 Math 1.5B 在零样本（zero-shot）设置下表现**很差**，验证准确率仅为 **2.5%**（125/5000）。其主要瓶颈在于**指令遵循能力不足**，亟需通过 SFT 或 RL 进行对齐训练。

# 4 Supervised Finetuning for MATH

## 4.3 SFT Experiment

**Problem (sft_experiment): Run SFT on the MATH dataset**

个人配置：两卡RTX3090，每张卡是24GB，一卡用于模型训练，另一卡用于vllm推理。

由于24GB显存过小，所以先对从hugging face下载下来的数据集进行了一遍过滤，将tokenize之后长度超过 `max_length` 的去除，这里 `max_length=512` ，这样是的 `micro_batch_size = 4`  是可行的。代码如下：

```python
prompt = r1_zero_prompt_template.format(question=row['problem'])
answer = str(row['answer'])
output_text = row['solution'] + '</think> <answer>' + answer + '</answer>'
# 计算token长度
prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
output_len = len(tokenizer.encode(output_text, add_special_tokens=False))
total_len = prompt_len + output_len
if total_len <= max_length:
    # 符合要求
```

对于 `7500` 条数据，经过过滤之后得到 `5832` 条数据。

按照要求进行训练，得到在不同大小的训练集上面进行训练得到的loss：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260321102831742.png" alt="image-20260321102831742" style="zoom:80%;" />

以及在eval数据集上面的正确率（每50个step进行一次eval）：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260321102636323.png" alt="image-20260321102636323" style="zoom:67%;" />

由于紫色的那条曲线是表示在全部的训练集上面进行训练，所以需要较大的train_step，因此eval_step也较多。

可以看到最好的效果是在MATH数据集的eval数据集上面达到了 41% 的正确率。



然后按照题目要求将模型能够回答正确的问题过滤了出来，注意这里过滤出来的sft数据中的 `output` 仍然是 `ground_truth` 而不是模型自己的 `response`，这和后面的 expert iteration 以及 GRPO 是不同的。

过滤出来228个训练样本，得到的loss曲线如下：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260322160115306.png" alt="image-20260322160115306" style="zoom:80%;" />

其中紫色曲线的是在所有的样本上训练的loss曲线，而黄色曲线是在前256个样本上训练的lossu曲线，而粉红色曲线是在过滤出来的228个样本上进行训练的，可以看到loss曲线下降很快。

下面是对应的正确率：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260322162149321.png" alt="image-20260322162149321" style="zoom:80%;" />

可以看到在228个样本上训练出来的模型的正确率达到了42%！这也说明了在SFT的时候主要是规范模型输出的格式而不是让模型学会新的世界知识。

# 5 Expert Iteration for MATH

**Problem (expert_iteration_experiment): Run expert iteration on the MATH dataset**

采样参数中的 `max_tokens` 设置为512， `rollouts=4`，其他的参数和作业要求一样。

首先看loss曲线：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260322144745736.png" alt="image-20260322144745736" style="zoom:67%;" />

loss下降很快(相比于直接SFT)是因为模型在自己能回答对的问题上面肯定表现更好，而每次都会上升一段距离是因为进入到下一个expert iteration了，模型需要在新的数据集上上面进行拟合。 

然后看在eval数据集上的表现，分别是格式正确率和答案正确率：

![image-20260322144841227](https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260322144841227.png)

可以看到总体效果没有直接SFT来的好，可能是因为模型自己生成的思维链不如人工标注的思维链，导致模型学习效果不好。

# 6 Primer on Policy Gradients

# 7 Group Relative Policy Optimization

## **7.2 Implementation**

**Problem (grpo_train_loop): GRPO train loop**

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260321104430212.png" alt="image-20260321104430212" style="zoom: 80%;" />

总体来看在格式正确率上面和答案正确率上面都是在提升的。

# **8 GRPO Experiments**

**Problem (grpo_learning_rate): Tune the learning rate**

在不同的lr下得到的正确率曲线如下所示：

<img src="C:\Users\jkd\AppData\Roaming\Typora\typora-user-images\image-20260323193232595.png" alt="image-20260323193232595" style="zoom:80%;" />

从上图可以看到 `lr=3e-5` 的表现较好。只训练了25个grpo_step就能达到30%的正确率，这里由于时间原因就没有继续训练下去，但满足题目的 要求了。

**Problem (grpo_baselines): Effect of baselining**

下图中绿色的是 `reinforce_with_baseline`，蓝色的是 `no baseline`， 按照下面的正确率曲线，我们在后面的实验里选择 `reinforce_with_baseline` 

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260323193526842.png" style="zoom:80%;" />

**Problem (think_about_length_normalization)**

第一种方式是除以生成的token的长度，这使得每个样本对于这个batch的贡献差不多。但是会导致再短回复的时候每个token的梯度会很大，导致训练不稳定。

第二种方式是除以最大长度，这样使得训练时梯度稳定。但是会导致长回复占主导地位。

如果response的长度差不多，那么第一种方式会更好，否则应该选择第二种方式。当然也可以设置一个超参数 $\alpha$，按比例对这两种方法进行混合。

**Problem (grpo_length_normalization)**

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260323202530041.png" alt="image-20260323202530041" style="zoom:80%;" />

上图中，绿色的是 `mask_mean`，而红色的是 `mask_normalize`，可以看到使用了 `mask_normalize` 的正确率更高。

然后我们看两种方法对应的 `grad_norm`：

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260323202920859.png" alt="image-20260323202920859" style="zoom:80%;" />

可以看到使用 `mask_mean` 对应的梯度更大，这符合我们上面的推论。而 `mask_normalize` 对应的梯度很稳定。

**Problem (grpo_group_standard_deviation): Effect of standard deviation normalization**

<img src="https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260323223247590.png" alt="image-20260323223247590" style="zoom:80%;" />

上图中，红色的是使用了 standard deviation normalization，粉红色的没有使用。可以看到**没有使用** standard deviation normalization 的准确率更高。

**Problem (grpo_off_policy_sweep): Off-policy GRPO hyperparameter sweep**

我选择了不同的 `epochs_per_rollout_batch` 和 `train_batch_size`，发现 `epochs_per_rollout_batch` 越小，并且当 `epochs_per_rollout_batch` 相同时，`train_batch_size` 越大越好。

![image-20260325085848879](https://typora-jkd.oss-cn-hangzhou.aliyuncs.com/%20img/image-20260325085848879.png)



**Problem (grpo_off_policy_clip_ablation): Off-policy GRPO-Clip ablation**



**Problem (grpo_prompt_ablation): Prompt ablation**