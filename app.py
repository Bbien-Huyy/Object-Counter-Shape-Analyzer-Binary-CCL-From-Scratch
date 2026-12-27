import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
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

uploaded_file = st.file_uploader(
    "Tải ảnh cần phân tích",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded_file is None:
    st.info("Vui lòng tải ảnh lên để bắt đầu.")
    st.stop()

try:
    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)
except Exception as error:
    st.error(f"Không thể đọc ảnh: {error}")
    st.stop()

st.subheader("Ảnh đầu vào")
st.image(image, width=400)

# ==============================
# 3. Chạy thuật toán
# ==============================

if st.button("Phân tích ảnh", type="primary"):

    try:
        with st.spinner("Đang xử lý ảnh..."):
            result = run_pipeline(
                img,
                thresh=thresh,
                invert=invert,
                morph_ops=morph_ops,
                connectivity=connectivity,
                ccl_method=ccl_method,
                min_area=int(min_area)
            )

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

        c4, c5 = st.columns(2)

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

    except Exception as error:
        st.error(f"Lỗi xử lý ảnh: {error}")
        st.exception(error)