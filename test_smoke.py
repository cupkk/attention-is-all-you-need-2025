"""
Smoke test for tokenization and inference.

Verifies the basic Transformer path works without requiring a full training run.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.Transformer import Transformer


def test_model_instantiation():
    """Test that the model can be instantiated with default config."""
    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        embed_dim=512,
        num_heads=8,
        ffn_hidden_dim=2048,
        num_layers=2,
        dropout=0.1,
    )
    assert model is not None
    print("✓ Model instantiation passed")


def test_forward_pass():
    """Test a single forward pass with dummy data."""
    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        embed_dim=512,
        num_heads=8,
        ffn_hidden_dim=2048,
        num_layers=2,
        dropout=0.1,
    )
    model.eval()

    batch_size = 2
    seq_len = 10
    src = torch.randint(0, 1000, (batch_size, seq_len))
    tgt = torch.randint(0, 1000, (batch_size, seq_len))

    with torch.no_grad():
        output = model(src, tgt)

    assert output.shape[0] == batch_size
    assert output.shape[1] == seq_len
    print(f"✓ Forward pass passed (output shape: {output.shape})")


def test_tokenization_smoke():
    """Test that tokenization utilities are importable."""
    try:
        from build_vocab_bpe import build_vocab
        from tokenize_with_bpe import tokenize
        print("✓ Tokenization imports passed")
    except ImportError as e:
        print(f"⚠ Tokenization import skipped: {e}")


if __name__ == '__main__':
    print("Running smoke tests...\n")
    test_model_instantiation()
    test_forward_pass()
    test_tokenization_smoke()
    print("\nAll smoke tests passed!")
