# Phần báo cáo của TV1

## 2.2 Dữ liệu
Dữ liệu là bài đăng sản phẩm tiếng Việt thu từ Chợ Tốt (chotot.com), thuộc 8 nhóm danh mục đồ điện tử.
Mỗi bài gồm mã bài (listing_id, dạng "ct" + mã tin), tiêu đề, mô tả, thông số, danh mục và đường dẫn.
Chương trình lấy danh sách tin theo danh mục (song song), bài nào thiếu mô tả thì gọi thêm trang chi tiết;
chạy đa luồng, có thử lại khi lỗi và lưu checkpoint. Cào tối thiểu 1700 bài thô rồi mới lọc ở bước tiền xử lý.

## Tiền xử lý
Chuẩn hóa Unicode NFC, bỏ HTML, liên kết, email, số điện thoại, câu mẫu của sàn; chuẩn hóa khoảng trắng
và đơn vị đo (ví dụ "1,5 Lít" thành "1.5l"). Loại bài thiếu trường bắt buộc, mô tả dưới 20 từ, trùng mã,
trùng nội dung, gần trùng (cosine từ 0.95). Tách từ bằng pyvi, tách token bằng NLTK, bỏ stopword.
Đầu vào mô hình gồm tên và mô tả, không ghép danh mục để tránh lộ nhãn.

## 3.3
Số liệu lấy từ artifacts/eda/:

| Chỉ số | Giá trị | Nguồn |
|---|---|---|
| Số bài thu / loại / sạch | 1960 / 98 / 1862 | eda_summary.csv |
| Tỷ lệ thiếu mô tả | 0% | eda_summary.csv, missing_values.csv |
| Số ngành hàng | 8 | eda_summary.csv |
| Số từ trung vị tiêu đề / mô tả | 8 / 59 | eda_summary.csv |
| Train / Dev / Test | 1303 / 279 / 280 | splits.csv |
| Kích thước ma trận TF-IDF | 1862 x 12996 | X_tfidf.npz |

Lý do loại bài:

| ly_do          |   so_dong |
|:---------------|----------:|
| mô tả quá ngắn |        91 |
| gần trùng      |         6 |
| trùng nội dung |         1 |

TF-IDF dùng unigram và bigram, min_df=2, max_df=0.8, tối đa 20000 đặc trưng, sublinear_tf;
vocabulary và IDF chỉ fit trên Train rồi transform toàn bộ theo thứ tự trong vector_index.csv.

# Nhận xét EDA (sinh tự động từ số liệu)
- Thu 1960 bài, loại 98, còn 1862 bài.
- Thiếu mô tả: 0 bài (0.0%).
- Ngành nhiều nhất: Thiết bị đeo thông minh (244); ít nhất: Linh kiện máy tính (220).
- Các từ phổ biến: máy, giá, đẹp, ram, không, màn_hình, pin, bán, sạc, ssd.

Biểu đồ: xem thư mục artifacts/eda/.
