"""Download the pinned model from its official publisher (weights as safetensors only, no code)."""
import hashlib
import os
import time

# One plain resumable connection. The default downloader opens many at once, which was seen
# to choke a VPN tunnel until the whole PC lost its internet.
os.environ["HF_HUB_DISABLE_XET"] = "1"

from .settings import MODEL_DIR, MODEL_FILES, MODEL_ID, MODEL_REVISION

MARK = MODEL_DIR / ".ready"
SHA256 = {"model-00000-of-00001.safetensors": "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c"}


def ready() -> bool:
    return MARK.exists() and MARK.read_text() == MODEL_REVISION


def main():
    if ready():
        return
    print("正在下载小怪兽的大脑（约 5 GB，只需要一次，断了会接着下）……", flush=True)
    from huggingface_hub import snapshot_download
    for attempt in range(20):
        try:
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR, allow_patterns=MODEL_FILES,
                              max_workers=1)
            break
        except Exception as e:
            print(f"网络断了一下（{type(e).__name__}），5 秒后接着下……", flush=True)
            time.sleep(5)
    else:
        raise SystemExit("一直连不上 huggingface.co，请检查网络后再打开一次，会从断的地方继续。")
    for name, want in SHA256.items():
        with open(MODEL_DIR / name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                (MODEL_DIR / name).unlink()
                raise SystemExit("下载的文件不完整，已经删掉，请再打开一次重新下载。")
    MARK.write_text(MODEL_REVISION)
    print("大脑下载好了，校验通过。", flush=True)


if __name__ == "__main__":
    main()
