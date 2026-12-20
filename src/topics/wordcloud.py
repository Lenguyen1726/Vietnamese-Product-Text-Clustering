"""Starter file. Owner: TV4 – Ngọc Minh."""


from pathlib import Path
import math
from wordcloud import WordCloud


def generate_wordclouds(
    keywords_df,
    output_dir="artifacts/topics/wordclouds",
    font_path=None,
    max_words=50
):
    # Kiểm tra các cột cần thiết
    required_columns = ["cluster_id", "keyword", "weight"]

    for column in required_columns:
        if column not in keywords_df.columns:
            raise ValueError(f"Thiếu cột: {column}")

    # Tạo thư mục lưu ảnh nếu chưa tồn tại
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Lưu đường dẫn ảnh của từng cụm
    saved_files = {}

    # Lấy danh sách các cụm
    cluster_ids = sorted(keywords_df["cluster_id"].dropna().unique())

    for cluster_id in cluster_ids:

        # Lấy từ khóa thuộc cụm hiện tại
        cluster_keywords = keywords_df[
            keywords_df["cluster_id"] == cluster_id
        ]

        # Chuyển từ khóa và trọng số thành dictionary
        frequencies = {}

        for _, row in cluster_keywords.iterrows():
            keyword = str(row["keyword"]).strip()
            weight = float(row["weight"])

            if keyword and math.isfinite(weight) and weight > 0:
                frequencies[keyword] = weight

        # Bỏ qua cụm không có từ khóa hợp lệ
        if not frequencies:
            print(f"Cluster {cluster_id}: Không có từ khóa hợp lệ.")
            continue

        # Tạo WordCloud
        wordcloud = WordCloud(
            width=1200,
            height=800,
            background_color="white",
            font_path=font_path,
            max_words=max_words,
            collocations=False,
            random_state=0
        )

        wordcloud.generate_from_frequencies(frequencies)

        # Lưu ảnh riêng cho từng cụm
        file_path = output_dir / f"cluster_{cluster_id}_wordcloud.png"

        wordcloud.to_file(str(file_path))

        saved_files[cluster_id] = str(file_path)

        print(f"Đã lưu WordCloud: {file_path}")

    return saved_files

