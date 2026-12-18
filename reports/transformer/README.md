# Sinh bộ ba tri thức từ văn bản bằng Transformer

Mở **main.tex** để đọc và sửa toàn bộ nội dung báo cáo, từ tóm tắt và bảng thuật ngữ đến thực nghiệm, phân tích lỗi, kết luận và tài liệu tham khảo. Chọn **XeLaTeX** để biên dịch, với `IEEEtran.cls` và thư mục hình PDF vector `figures/` đặt cạnh `main.tex`.

```sh
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

Nếu dùng Overleaf, tải lên gói ZIP, chọn `main.tex` làm tài liệu chính và đặt trình biên dịch là XeLaTeX. Bản thử trên Windows dùng Times New Roman, Arial và Consolas. Khi thiếu các phông này, nguồn dùng TeX Gyre Termes, TeX Gyre Heros và Latin Modern Mono. Số dòng mỗi trang có thể thay đổi.

Mục IV trong `main.tex` trình bày kiến trúc, attention masks và năm tầng cải tiến. Sơ đồ kiến trúc dùng `figures/architecture.pdf`.

## Chỉnh hình

Chạy từ thư mục chứa `main.tex`. Tất cả hình chèn trong báo cáo là PDF vector riêng trong `figures/`. Sơ đồ kiến trúc và biểu đồ loss dùng TikZ và PGFPlots. Bốn hình mới dùng Python, NumPy và Matplotlib.

```sh
xelatex -halt-on-error -output-directory=figures architecture.tex
xelatex -halt-on-error -output-directory=figures loss-plot.tex
python plot_figures.py
```

- `architecture.tex` dựng lại sơ đồ với nhãn tiếng Anh theo bố cục, màu và hướng mũi tên của `reports/figures/transformer_arch.png`.
- `loss-plot.tex` dùng các tọa độ trong `loss.tex` cho mọi epoch của hai mô hình Base và Improved. `style-fig.tex` quy định kiểu khối và đường nối.

- `plot_figures.py` tạo `learning-rate.pdf`, `decoding-speed.pdf`, `validation-test.pdf` và `attention-masks.pdf`. Các điểm learning rate dùng trường `lr` cuối từng epoch. Biểu đồ tốc độ lấy Greedy không đệm ở lượt γ = 4 làm mốc chung. Biểu đồ chất lượng dùng Micro-F1 của từng nhóm theo số bộ ba tham chiếu.

## Nguồn và kiểm chứng

Nội dung phát triển từ **NLP report.docx**. Các đợt cải tiến bám theo mục 5 của **Bao_cao_Cai_tien_Transformer_Text2KG_Final_clean.docx**. Tên tác giả và thứ tự theo mẫu `reports/example/main.tex`. Địa chỉ thư điện tử không được đưa vào vì hai mục đầu trong mẫu trùng nhau.

Từ thư mục gốc kho mã đã cài môi trường dự án, chạy `python reports/transformer/prepare_results.py` để tính lại phân bố dữ liệu, đối chiếu điểm cơ sở, tính các nhóm chồng lấn và tạo lại `loss.tex`. Chương trình chỉ đọc dữ liệu, nhật ký và dự đoán có sẵn. Không cần chạy lại huấn luyện.

- Bản cơ sở dùng `src/models/transformer/normal_transformer/best/run-01/`. Hai tệp dự đoán kết thúc bằng `max512-predictions.jsonl` có đủ 1.779 văn bản. Các mẫu 746, 844 và 224 là đầu ra greedy. Nhóm chồng lấn xét cặp chủ thể và đối tượng có thứ tự trong tập bộ ba tham chiếu sau loại trùng.
- Đợt 1 dùng `hung_result_1/history_improved.json` và `eval_improved.json` cho đường mất mát và phép đo 29,39%. Đây là đợt có tên result_hung trong báo cáo kỹ thuật.
- Đợt 2 dùng `hung_result_2/eval_all_5_modes_g4.json`, `eval_spec_g6.json`, `eval_validation_seen.json` và `error_analysis_test.json`. Mốc phân tích là 29,10%. Tỷ số 2,09 lần dùng hai phép đo khác lượt. Tỷ số cùng lượt ở gamma 6 với greedy có đệm là 1,82 lần.
- Mẫu 2 và 71 đối chiếu dự đoán Base với `hung_result_2/error_analysis_test.json` theo câu nguồn.
- Các giới hạn sinh cho baseline và các đợt cải tiến được phân biệt trong mục V. Các phép đo chất lượng dùng cùng tập kiểm thử, nhưng không đủ thông tin để xác nhận cùng giới hạn sinh. Không dùng tốc độ đo theo lô của baseline làm mốc cho PLD-v2.

Mã nguồn tự chứa các mục tài liệu tham khảo. Mỗi tiêu đề trong danh mục liên kết tới bài báo hoặc kho mã gốc.
