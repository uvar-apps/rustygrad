"""Regenerate the byte-packed IQ grids from this checkout's GGML constants."""
from pathlib import Path
from tinygrad.runtime.autogen import ggml_common

def tables():
  for name, width in [("iq2xxs",8),("iq2xs",8),("iq2s",8),("iq1s",8),("iq3xxs",4),("iq3s",4)]:
    yield b"".join(int(v).to_bytes(width, "little") for v in getattr(ggml_common, name+"_grid"))

if __name__ == "__main__":
  Path(__file__).with_name("src").joinpath("llm/iq.bin").write_bytes(b"".join(tables()))
