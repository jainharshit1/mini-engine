from engine.qwen3 import load_config, load_weights

if __name__ == "__main__":
    cfg, W = load_config(), load_weights()
    for k in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "intermediate_size", "rms_norm_eps", "rope_theta", "tie_word_embeddings"]:
        print(k, "=", cfg[k])
    print(len(W), "tensors")
    for name, t in W.items():
        if name.startswith("model.layers.") and not name.startswith("model.layers.0."):
            continue                                        # layer 0 is enough; the rest repeat
        print(f"{name:55s} {tuple(t.shape)}")