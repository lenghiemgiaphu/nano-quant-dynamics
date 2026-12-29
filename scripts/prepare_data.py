import argparse
import os
import numpy as np
from tqdm import tqdm


def build_synthetic_dataset(out_dir: str, vocab_size: int = 4096, train_tokens: int = 200_000, val_tokens: int = 20_000):
    """Create random uint16 token files for fast offline smoke testing."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    train_arr = rng.integers(0, vocab_size, size=train_tokens, dtype=np.uint16)
    val_arr = rng.integers(0, vocab_size, size=val_tokens, dtype=np.uint16)
    train_arr.tofile(os.path.join(out_dir, "train.bin"))
    val_arr.tofile(os.path.join(out_dir, "val.bin"))
    print(f"[Synthetic] Saved train.bin ({train_tokens:,} tokens) and val.bin ({val_tokens:,} tokens) to {out_dir}")


def build_tinystories_dataset(
    out_dir: str,
    vocab_size: int = 4096,
    tokenizer_samples: int = 50_000,
    max_train_stories: int = 600_000,
    max_val_stories: int = 10_000,
    batch_size: int = 2048,
):
    """Train a BPE-4096 tokenizer on TinyStories and export uint16 train.bin / val.bin."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    os.makedirs(out_dir, exist_ok=True)
    print("Loading TinyStories from Hugging Face...")
    ds_train = load_dataset("roneneldan/TinyStories", split="train")
    ds_val = load_dataset("roneneldan/TinyStories", split="validation")

    if max_train_stories is not None and max_train_stories > 0:
        n_train = min(max_train_stories, len(ds_train))
        ds_train = ds_train.select(range(n_train))
    if max_val_stories is not None and max_val_stories > 0:
        n_val = min(max_val_stories, len(ds_val))
        ds_val = ds_val.select(range(n_val))

    tok_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        tokenizer = Tokenizer.from_file(tok_path)
    else:
        print(f"huấn luyện BPE tokenizer (vocab={vocab_size}) on {min(tokenizer_samples, len(ds_train)):,} stories...")
        tokenizer = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|endoftext|>", "<|pad|>"],
        )

        def text_iter():
            limit = min(tokenizer_samples, len(ds_train))
            for i in range(limit):
                txt = ds_train[i]["text"]
                if txt:
                    yield txt

        tokenizer.train_from_iterator(text_iter(), trainer=trainer)
        tokenizer.save(tok_path)
        print(f"Saved tokenizer to {tok_path}")

    eot_id = tokenizer.token_to_id("<|endoftext|>")
    if eot_id is None:
        eot_id = 0

    def encode_split(dataset, bin_path: str, desc: str):
        total_tokens = 0
        with open(bin_path, "wb") as f:
            for start in tqdm(range(0, len(dataset), batch_size), desc=desc):
                end = min(start + batch_size, len(dataset))
                texts = [t if t is not None else "" for t in dataset[start:end]["text"]]
                encodings = tokenizer.encode_batch(texts)
                chunk = []
                for enc in encodings:
                    chunk.extend(enc.ids)
                    chunk.append(eot_id)
                arr = np.asarray(chunk, dtype=np.uint16)
                arr.tofile(f)
                total_tokens += len(arr)
        print(f"Wrote {total_tokens:,} tokens to {bin_path}")

    encode_split(ds_train, os.path.join(out_dir, "train.bin"), "Tokenizing train")
    encode_split(ds_val, os.path.join(out_dir, "val.bin"), "Tokenizing val")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data/tinystories")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--tokenizer_samples", type=int, default=50_000)
    parser.add_argument("--max_train_stories", type=int, default=600_000)
    parser.add_argument("--max_val_stories", type=int, default=10_000)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        build_synthetic_dataset(args.out_dir, vocab_size=args.vocab_size)
    else:
        build_tinystories_dataset(
            out_dir=args.out_dir,
            vocab_size=args.vocab_size,
            tokenizer_samples=args.tokenizer_samples,
            max_train_stories=args.max_train_stories,
            max_val_stories=args.max_val_stories,
        )


if __name__ == "__main__":
    main()