# Data Dictionary

## listings_raw.csv
Các cột nên có (tùy nguồn thu thập):
- `listing_id`: mã duy nhất do nhóm tạo hoặc lấy từ nguồn.
- `title`: tiêu đề bài đăng.
- `description`: mô tả sản phẩm.
- `price`: giá nếu có.
- `category`: danh mục nguồn cung cấp nếu có; không bắt buộc và không dùng làm nhãn huấn luyện.
- `source`: nguồn thu thập.
- `url`: URL bài đăng nếu được phép lưu.

## listings_clean.csv
- `listing_id`
- `text_raw`
- `text_clean`
- `tokens` (có thể là chuỗi token đã tách)

## splits.csv
- `listing_id`
- `split` (`train`, `dev`, `test`)
- `random_seed` hoặc seed được ghi trong cấu hình chạy

Không tạo `reference_label` trong phiên bản cấu trúc này.

## Cluster label files
- `listing_id`
- `vectorization`
- `algorithm`
- `n_clusters`
- `random_state`
- `cluster_id`
