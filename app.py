import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
from hashlib import sha256
from PIL import Image, ImageDraw
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="Object Counter & Shape Analyzer",
    page_icon="🔍",
    layout="wide"
)

st.title("Object Counter & Shape Analyzer")
st.caption("Đồ án Phân tích và Xử lý ảnh - MTH10317")

st.markdown(
    "Ứng dụng đếm đối tượng và phân tích hình dạng "
    "sử dụng thuật toán xử lý ảnh của nhóm."
)

# ==============================
# 1. Thiết lập tham số
# ==============================

st.sidebar.header("Thiết lập tham số")

threshold_mode = st.sidebar.selectbox(
    "Phương pháp phân ngưỡng",
    ["Otsu tự động", "Thủ công"]
)

thresh = None

if threshold_mode == "Thủ công":
    thresh = st.sidebar.slider(
        "Ngưỡng phân đoạn",
        0, 255, 128
    )

invert_mode = st.sidebar.selectbox(
    "Đảo ảnh nhị phân",
    ["Tự động", "Không đảo", "Đảo ảnh"]
)

invert = {
    "Tự động": None,
    "Không đảo": False,
    "Đảo ảnh": True
}[invert_mode]

connectivity = st.sidebar.radio(
    "Kiểu liên thông",
    [4, 8],
    index=1
)

ccl_method = st.sidebar.selectbox(
    "Thuật toán gán nhãn",
    ["two_pass", "bfs"]
)

min_area = st.sidebar.number_input(
    "Diện tích tối thiểu (pixel)",
    min_value=1,
    value=20,
    step=1
)
# Thiết lập xử lý hình thái
st.sidebar.subheader("Xử lý hình thái")

morph_mode = st.sidebar.selectbox(
    "Chế độ xử lý hình thái",
    ["Mặc định", "Không sử dụng", "Tùy chỉnh"]
)

morph_ops = None

if morph_mode == "Không sử dụng":
    morph_ops = []

elif morph_mode == "Tùy chỉnh":
    selected_ops = st.sidebar.multiselect(
        "Phép toán hình thái",
        ["erosion", "dilation", "opening", "closing", "gradient"],
        default=["opening", "closing"]
    )

    kernel_shape = st.sidebar.selectbox(
        "Hình dạng Kernel",
        ["rect", "cross", "ellipse"],
        index=2
    )

    kernel_size = st.sidebar.select_slider(
        "Kích thước Kernel",
        options=[1, 3, 5, 7, 9, 11, 13, 15],
        value=3
    )

    morph_ops = [
        (op, kernel_shape, kernel_size)
        for op in selected_ops
    ]
# ==============================
# 2. Tải ảnh đầu vào
# ==============================

data_dir = Path(__file__).resolve().parent / "data"
sample_paths = sorted(
    path for folder in ("standard", "synthetic")
    for path in (data_dir / folder).rglob("*")
    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)
source = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Ảnh mẫu có sẵn"])
if source == "Tải ảnh lên":
    image_source = st.file_uploader(
        "Tải ảnh cần phân tích",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
else:
    if not sample_paths:
        st.warning("Không tìm thấy ảnh mẫu.")
        st.stop()
    image_source = st.selectbox(
        "Chọn ảnh mẫu", sample_paths,
        format_func=lambda path: path.relative_to(data_dir).as_posix()
    )

if image_source is None:
    st.info("Vui lòng tải ảnh lên để bắt đầu.")
    st.stop()

try:
    with Image.open(image_source) as opened:
        image = opened.convert("RGB")
    img = np.array(image)
except Exception as error:
    st.error(f"Không thể đọc ảnh: {error}")
    st.stop()

# Không hiển thị kết quả cũ khi ảnh hoặc tham số thay đổi.
analysis_key = (
    img.shape, sha256(img.tobytes()).hexdigest(), thresh, invert,
    None if morph_ops is None else tuple(morph_ops),
    connectivity, ccl_method, int(min_area)
)
if st.session_state.get("analysis_key") != analysis_key:
    st.session_state.pop("result", None)
    st.session_state["analysis_key"] = analysis_key

st.subheader("Ảnh đầu vào")
st.image(image, width=400)

# ==============================
# 3. Chạy thuật toán
# ==============================

if st.button("Phân tích ảnh", type="primary"):

    st.session_state.pop("result", None)
    try:
        with st.spinner("Đang xử lý ảnh..."):
            st.session_state["result"] = run_pipeline(
                img,
                thresh=thresh,
                invert=invert,
                morph_ops=morph_ops,
                connectivity=connectivity,
                ccl_method=ccl_method,
                min_area=int(min_area)
            )

    except Exception as error:
        st.error(f"Lỗi xử lý ảnh: {error}")
        st.exception(error)

if "result" in st.session_state:
    result = st.session_state["result"]
    st.success("Xử lý ảnh thành công!")

    # ==============================
    # 4. Thống kê tổng quan
    # ==============================

    st.subheader("Kết quả tổng quan")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Số lượng đối tượng",
        result["count"]
    )

    col2.metric(
        "Ngưỡng phân đoạn",
        result["threshold_used"]
    )

    col3.metric(
        "Thời gian xử lý",
        f'{result["timings_ms"]["total"]:.2f} ms'
    )

    # ==============================
    # 5. Hiển thị các giai đoạn
    # ==============================

    st.subheader("Các giai đoạn xử lý ảnh")

    c1, c2, c3 = st.columns(3)

    c1.image(
        img,
        caption="1. Ảnh gốc"
    )

    c2.image(
        result["gray"],
        caption="2. Ảnh xám",
        clamp=True
    )

    c3.image(
        (result["binary"] > 0).astype(np.uint8) * 255,
        caption="3. Ảnh nhị phân"
    )

    c4, c5, c6 = st.columns(3)

    c4.image(
        (result["cleaned"] > 0).astype(np.uint8) * 255,
        caption="4. Ảnh sau xử lý hình thái"
    )

    labels = np.asarray(result["labels"]).copy()

    # Chỉ hiển thị các đối tượng đã vượt qua bộ lọc diện tích
    valid_ids = [obj["id"] for obj in result["objects"]]

    # Đưa các nhãn không hợp lệ về nền đen
    labels[~np.isin(labels, valid_ids)] = 0

    rng = np.random.default_rng(42)

    colors = rng.integers(
        50, 256,
        size=(int(labels.max()) + 1, 3),
        dtype=np.uint8
    )

    colors[0] = [0, 0, 0]

    colored_labels = colors[labels.astype(int)]

    c5.image(
        colored_labels,
        caption="5. Ảnh gán nhãn đối tượng"
    )

    # Vẽ kết quả trên bản sao ảnh gốc, không thay đổi dữ liệu đầu vào.
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for obj in result["objects"]:
        x, y, w, h = obj["bbox"]
        cx, cy = (round(value) for value in obj["centroid"])
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline="lime", width=2)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill="red", outline="white")
        label = f'#{obj["id"]} {obj["shape_label"]}'
        left, top, right, bottom = draw.textbbox((0, 0), label)
        tw, th = right - left, bottom - top
        tx = max(0, min(x, annotated.width - tw - 4))
        ty = max(0, y - th - 4)
        draw.rectangle((tx, ty, tx + tw + 4, ty + th + 4), fill="black")
        draw.text((tx + 2 - left, ty + 2 - top), label, fill="white")

    c6.image(annotated, caption="6. Ảnh kết quả vẽ khung và nhãn")

    # ==============================
    # 6. Thông tin đối tượng
    # ==============================

    st.subheader("Thông tin các đối tượng")

    objects = result["objects"]

    if len(objects) > 0:
        df = pd.DataFrame(objects)

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(
            label="Tải kết quả CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="object_analysis.csv",
            mime="text/csv"
        )
    else:
        st.warning("Không phát hiện đối tượng phù hợp.")

    # ==============================
    # 7. Thời gian xử lý
    # ==============================

    st.subheader("Thời gian xử lý từng giai đoạn")

    timings = result["timings_ms"]

    timing_df = pd.DataFrame({
        "Giai đoạn": [
            key for key in timings if key != "total"
        ],
        "Thời gian (ms)": [
            value for key, value in timings.items()
            if key != "total"
        ]
    })

    st.dataframe(
        timing_df,
        use_container_width=True
    )

    st.bar_chart(
        timing_df.set_index("Giai đoạn")
    )

