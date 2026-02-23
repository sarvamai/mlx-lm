import time
import mlx.core as mx
import argparse
from mlx_lm import load, generate

def benchmark(model_path, isl, osl, kv_bits=None):
    print(f"\n--- Benchmarking ISL: {isl} / OSL: {osl} (KV-bits: {kv_bits}) ---")
    model, tokenizer = load(model_path)
    
    # Create synthetic prompt
    # Using a common word to ensure stable tokenization length
    # Sarvam's vocabulary is 262k, " the" is a safe token.
    token_str = " the"
    token_id = tokenizer.encode(token_str, add_special_tokens=False)
    # Ensure we only have one token
    if len(token_id) > 1:
        token_id = [token_id[0]]
    
    prompt_tokens = token_id * isl
    prompt = tokenizer.decode(prompt_tokens)
    
    # Verify length
    ids = tokenizer.encode(prompt)
    if len(ids) != isl:
        print(f"Adjusting prompt... (current: {len(ids)})")
        if len(ids) > isl:
            ids = ids[:isl]
        else:
            ids = ids + [ids[0]] * (isl - len(ids))
        prompt = tokenizer.decode(ids)

    print(f"Verified Prompt Length: {len(tokenizer.encode(prompt))} tokens")

    # Measurement
    # mlx_lm.generate handles prompt processing measurement internally
    print("Running generation...")
    generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=osl,
        verbose=True,
        kv_bits=kv_bits
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--isl", type=int, required=True)
    parser.add_argument("--osl", type=int, required=True)
    parser.add_argument("--kv-bits", type=int, default=None)
    args = parser.parse_args()
    
    benchmark(args.model, args.isl, args.osl, args.kv_bits)
