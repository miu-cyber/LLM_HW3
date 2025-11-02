核心必背十行代码

```
# 1. 导入库
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# 2. 定义训练 BPE 分词器的函数
def train_bpe(min_freq, vocab_size):
    tokenizer = Tokenizer(models.BPE())                     # 初始化空的 BPE 分词器
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()   # 按空格切分文本
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq)  # 设置 BPE 训练器
    tokenizer.train(["train.txt"], trainer)                # 在训练语料上训练模型
    return tokenizer

# 3. 训练一个模型并编码测试句子
tok = train_bpe(2, 50)
tokens = tok.encode("he is unfair and unaware and unresponsive").tokens
print(tokens)
```
