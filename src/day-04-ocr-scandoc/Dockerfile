# ScanDoc — bản headless (CLI). Không đóng gói giao diện Tk: container không có
# màn hình, và Ctrl+V lấy ảnh từ clipboard của máy thật không đi xuyên qua được.
# Giao diện thì chạy native, xem README.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# opencv-python-headless vẫn cần libglib; libgomp cho onnxruntime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cli.txt ./
RUN pip install -r requirements-cli.txt

# Tải sẵn model ONNX vào image để container chạy được hoàn toàn offline
# và lần chạy đầu không phải chờ ~15MB.
RUN python -c "from rapidocr import RapidOCR; RapidOCR(); print('models cached')"

COPY ocr_core.py exporters.py cli.py ./

# Chạy bằng user thường để file xuất ra không thuộc root trên máy host.
RUN useradd -m -u 1000 scandoc && mkdir -p /data/in /data/out && chown -R scandoc /data
USER scandoc

ENTRYPOINT ["python", "cli.py"]
CMD ["/data/in", "-o", "/data/out"]
