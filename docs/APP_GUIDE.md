# VietCluster 2.1 · Hướng dẫn chạy và kiểm chứng

## 1. Chọn gói

Dùng VietCluster 2.2 gọn (Full) để chạy. Gói giữ dữ liệu CSV và artifacts cần thiết. Bản 2.2 gốc giữ nhật ký, báo cáo đối chiếu, checkpoint và Excel xuất lại.

## 2. Mở ứng dụng trên Windows

Mở PowerShell ở thư mục có `app`, `src`, `artifacts` và `requirements-app.txt`. Chọn cùng môi trường Python cho hai lệnh.

```powershell
python -m pip install -r requirements-app.txt
python app/app.py --port 8501 --open
```

Nếu trình duyệt chưa mở, truy cập http://127.0.0.1:8501. Dừng máy chủ bằng Ctrl+C. Nếu cổng đang bận, dùng `--port 8502`. Tùy chọn `--open` chỉ mở trình duyệt mặc định. Các lần sau có thể nhấp đúp `Chay_VietCluster.bat` trên Windows. Tệp này ưu tiên Python trong `.venv` ở thư mục dự án rồi mới dùng `python` trên PATH.

Ứng dụng chạy cục bộ bằng Python với HTML, CSS và JavaScript. Sau khi cài thư viện, phần tra cứu, WordCloud và biểu đồ hoạt động ngoại tuyến. Liên kết tin gốc cần Internet và tin có thể đã hết hạn. Tránh nhập thông tin riêng tư vào ô tìm kiếm vì truy vấn nằm trong địa chỉ trên trình duyệt.

## 3. Kịch bản trình bày

1. Trong **Khám phá**, chọn cụm 4. Quan sát số bài, cụm từ nổi bật và ba bài đại diện. Mỗi chấm minh họa một bài Train, vị trí không biểu thị khoảng cách vector. Bấm **WordCloud** rồi phóng to ảnh.
2. Trong **Chủ đề cụm**, xem bảng đối chiếu tên gốc và gợi ý. Bấm vào cụm để xem trọng số và các mã bài chứa cụm từ. Mở một mã minh họa để đọc mô tả gốc, văn bản làm sạch và token. Khi lọc danh sách, WordCloud vẫn phản ánh toàn bộ cụm Train.
3. Trong **Thực nghiệm**, biểu đồ đường dùng trung bình theo các lượt chạy có sẵn. Chọn giữ cố định thuật toán hoặc biểu diễn, bật tắt đường và bấm phím mũi tên trên đồ thị. Mở bảng số để xem độ lệch chuẩn khi có dữ liệu.
4. Bấm **Biểu đồ 9 tổ hợp**. Chọn K chung và bấm **Áp dụng**. Chuyển giữa **Số bài** và **Tỷ lệ**. Mở bảng số liệu dưới biểu đồ để xem đồng thời hai đại lượng. CSV 9 tổ hợp chứa đủ các K từ 2 đến 10, cùng seed 0. Đây là kết quả Dev. Tùy chọn K chỉ điều khiển phần hiển thị.
5. Đặt K = 6, chọn cột T3. Kiểm tra 37/375 bài có điểm âm. Chọn bài `ct136316016` để xem cụm 2 và cụm 1. Khoảng cách trung bình tới các bài khác trong cụm được gán là 0,260209. Khoảng cách trung bình tới cụm khác gần nhất là 0,217564. Bài có s(i) = −0,163886. Xem tiêu đề, mô tả và từ khóa để giải thích trước khi kết luận.
6. Trong **Ranh giới cụm**, chọn **Gần 0 nhất · cả hai phía**. Danh sách sắp theo |s(i)| tăng dần. Các điểm âm mạnh và các điểm sát 0 trả lời hai câu hỏi khác nhau. Mục **Không âm** gồm s(i) ≥ 0. Bài thuộc cụm chỉ có một điểm được quy ước s(i) = 0 và không được dùng làm ví dụ ranh giới. Có thể lọc theo tên không dấu hoặc mã Dev.
7. Chọn tổ hợp hoặc K khác. Mỗi bên hiển thị 8 từ khóa c-TF-IDF của đúng tập Train tương ứng. Tên và WordCloud đã xuất cho cấu hình ứng dụng chỉ hiển thị khi đúng T3, K = 6, seed 0. Mã cụm ở các lần chạy khác nhau không có cùng ý nghĩa mặc định.
8. Tại **Tìm tương đồng**, chọn iPhone 15 Pro Max (`ct136340760`) để so hạng hai danh sách Top 5 có hai bài chung. Thử thêm mô tả `laptop Dell Core i5 RAM 8GB`. Chỉ 1.750 mã Train là ứng viên. Có thể lưu tối đa 100 mã tại trình duyệt. Mức trùng nhau không đo độ chính xác.

## 4. Đọc đúng số liệu

- Mô hình triển khai dùng kết quả chọn trên Dev. Silhouette trung bình T3 tại K = 6 là 0,238598, riêng seed 0 là 0,238438. Tỷ lệ âm trung bình qua ba seed là 10,22%, riêng seed 0 là 9,87%.
- Compactness, Separation và Silhouette dùng khoảng cách cosine. Gán truy vấn mới vào K-Means dùng quy tắc tâm gần nhất của nhóm. Truy hồi xếp hạng theo cosine similarity.
- Bảng K tốt nhất riêng dùng cho việc mô tả lựa chọn Dev. Biểu đồ cột dùng cùng K và cùng seed. Không dùng biểu đồ Dev làm kết quả Test. Mã đánh giá Test cũ dùng K riêng cho mỗi tổ hợp. Nhóm cần thống nhất bước này với mục 3.2.4 trước khi mở Test.
- Các điểm Silhouette âm gợi ý trường hợp cần kiểm tra, không đại diện số bài gán sai. Danh mục nguồn không phải nhãn chuẩn.
- Tệp `retrieval_dev_smoke.csv` lịch sử loại Test nhưng cho phép các bài Dev khác làm ứng viên. Chỉ dùng nó để kiểm tra hoạt động. Tìm kiếm trong app giới hạn ở Train.

## 5. Kiểm tra từ bản GitHub

`.gitignore` của nhóm bỏ qua phần lớn thư mục `artifacts/`. Nếu thiếu dữ liệu, lấy các thư mục tương ứng của đúng bản Full. Giữ `data/processed`, `artifacts/vectors`, `artifacts/vectorizers`, `artifacts/eda`, `artifacts/topics_core_retest`, `artifacts/evaluation_core_retest`, `artifacts/clustering_core_retest` và `artifacts/app_dev`. Không ghép kết quả từ các lần huấn luyện khác nhau.

Có thể tạo lại ba bảng phụ trong thư mục riêng, không cần huấn luyện lại.

```powershell
python scripts/build_app_data.py --output-dir reports/verify
```

Khi đã đối chiếu, nếu cần khôi phục bảng cho app, chạy lệnh trên không kèm `--output-dir reports/verify` rồi khởi động lại máy chủ. Các tệp gốc trong `src/` và kết quả phân cụm không bị ghi đè.

## 6. Kiểm thử

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

Dừng máy chủ bằng Ctrl+C trước khi đổi bộ dữ liệu. Giữ mã nguồn, dữ liệu và mô hình tương ứng với cùng phiên bản. Trên máy Windows chưa có Python trong PATH, có thể thay `python` bằng `py -3.10` cho cả hai lệnh.
