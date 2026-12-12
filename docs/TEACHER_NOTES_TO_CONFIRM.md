# Các ghi chú trong đề cương cần xác nhận với giảng viên

Tài liệu có một số ghi chú ở trang đầu và một số quy định được cụ thể hóa ở các chương sau. Bộ code TV3 ưu tiên phần phương pháp và phân công đã được chốt trong đề cương; các điểm dưới đây không được tự ý diễn giải thành yêu cầu mới.

## 1. Sáu tổ hợp chính hay chín tổ hợp?

- Ghi chú trang đầu đề cập 2 phương pháp gom cụm × 3 phương pháp biểu diễn = 6 tổ hợp.
- Mục 3.1.1 sau đó quy định T1–T6 là sáu tổ hợp chính và T7–T9 là ba tổ hợp K-Medoids dùng làm đối chứng.
- Vì vậy, runner hiện tại tạo đủ 9 tổ hợp, nhưng khi viết báo cáo cần phân biệt rõ 6 tổ hợp chính và 3 tổ hợp đối chứng.

## 2. Ghi chú Fuzzy Clustering

Trang đầu có ghi chú về phân cụm mờ (một topic có thể thuộc nhiều cụm). Tuy nhiên, mục 2.1.2 và phân công TV1–TV4 hiện tại chỉ chốt K-Means, Agglomerative và K-Medoids; chưa có API, tham số, đầu ra hay người phụ trách Fuzzy Clustering.

Bộ code này **không tự thêm Fuzzy C-Means** để tránh thay đổi phạm vi và phân công đã thống nhất. Cần hỏi giảng viên xem đây là ý tưởng tham khảo, yêu cầu bắt buộc hay nội dung đã được thay thế.

## 3. Điểm nhiễu / sai lệch so với nhãn thật

Trang đầu có ghi chú so sánh điểm nhiễu hoặc sai lệch với nhãn thật. Trong khi đó, mục 2.2 và rubric mô tả bài toán phân cụm không giám sát, cho phép thực hiện mà không cần gán nhãn thủ công; đề cương hiện tại không xác định cột nhãn chuẩn (ground-truth label).

Do không có nhãn thật, không thể tính accuracy, misclassification rate hoặc số điểm sai so với nhãn thật một cách hợp lệ. Bộ code TV3 thay vào đó lưu:

- Số lượng/tỷ lệ Silhouette âm, theo mục 3.2.4.
- Số vector rỗng/không hợp lệ và lý do trong mapping.
- Các dòng Silhouette âm cùng `listing_id`, cụm hiện tại và cụm lân cận gần nhất để kiểm tra thủ công.

Nếu giảng viên yêu cầu đo độ sai lệch với nhãn thật, nhóm cần được cung cấp hoặc thống nhất một bộ nhãn đánh giá độc lập; không tự tạo nhãn giả.

## 4. PhoBERT có đáp ứng tiêu chí mô hình học sâu không?

Đề cương xác định BKAI Vietnamese Bi-Encoder/PhoBERT-base-v2 là thành phần deep learning ở bước vectorization, đồng thời ghi rõ cần hỏi giảng viên liệu encoder pretrained ở bước vector hóa có được tính cho tiêu chí mô hình học sâu hay không.

Bộ code giữ nguyên thiết kế đã chốt: PhoBERT encoder + ba thuật toán clustering truyền thống. Không tự thêm Autoencoder, DEC hoặc deep clustering khi chưa có xác nhận.

## 5. Cách sử dụng các bảng kết quả

- Dev: dùng để khảo sát K và chọn cấu hình.
- Test: chỉ mở sau khi khóa cấu hình; bảng T1–T9 dùng seed 0, các seed còn lại có thể đưa vào phụ lục.
- Candidate trong `selected_configuration.json` chỉ là ứng viên theo Silhouette cosine trên Dev; quyết định triển khai cuối cùng còn phải xét kích thước cụm, độ ổn định, caption/keywords và Retrieval.
