from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# Step 1: Training file
train_file = "train.txt"


# Step 2: Define a function to train BPE tokenizer
def train_bpe(min_freq, vocab_size):
    tokenizer = Tokenizer(models.BPE())  # Initialize an empty BPE tokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()  # Split text by whitespace

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_freq
    )
    tokenizer.train([train_file], trainer)
    return tokenizer


# Step 3: Train three BPE models
settings = [
    (2, 20),
    (2, 50),
    (3, 50)
]

test_sentence = "he is unfair and unaware and unresponsive"

for min_f, vocab_s in settings:
    tok = train_bpe(min_f, vocab_s)
    tokens = tok.encode(test_sentence).tokens
    print(f"\n=== min_frequency={min_f}, vocab_size={vocab_s} ===")
    print(tokens)
