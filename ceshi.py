from pathlib import Path
from PIL import Image
import struct

path = Path(r"D:/HKI_Agent/data/candidate_media/11/1b3a51a02b9848d2aaf1e9affbd8ab9a.png")

data = path.read_bytes()

print("文件大小：", len(data), "bytes")
print("前 16 个字节：", data[:16].hex(" "))

# PNG 标准文件头
print("PNG 文件头正确：", data.startswith(
    b"\x89PNG\r\n\x1a\n"
))

# JPEG 文件头通常以 FF D8 FF 开始
print("JPEG 文件头：", data.startswith(b"\xff\xd8\xff"))

try:
    with Image.open(path) as im:
        print("Pillow 识别格式：", im.format)
        print("图片尺寸：", im.size)
        im.verify()

    with Image.open(path) as im:
        im.load()

    print("图片完整解码：成功")

except Exception as e:
    print("图片解码失败：", repr(e))