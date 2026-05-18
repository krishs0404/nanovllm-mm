import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanovllm.multimodal.messages import ImageInput, VlmMessage


def test_vlm_message():
    m = VlmMessage.user("hi", ImageInput("/tmp/x.jpg"))
    assert m.role == "user"
    assert len(m.images) == 1
