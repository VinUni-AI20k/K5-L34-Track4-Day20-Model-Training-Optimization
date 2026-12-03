# Chấm điểm Lab N20 · 100 điểm + 10 bonus

Chấm cách bạn làm thí nghiệm, không chấm mAP cao nhất. Model, framework và dataset là tuỳ chọn và **không** ảnh
hưởng điểm: dataset mặc định và dataset tự làm được chấm cùng một thang. Ba kỹ thuật thất bại được giải thích đúng có thể đạt điểm cao
hơn một kỹ thuật "thắng" 0.02 mAP trên một seed.

| Điểm | Mục | Điểm cao khi |
|---:|---|---|
| 15 | **Baseline và dữ liệu** | Bài toán, metric và người dùng được nói rõ. Split không rò rỉ (chia theo nguồn nếu có video/buổi chụp). Có số đo trên val. LR thật sự được ghi (không chỉ `lr0`). Lệnh chạy lại được. |
| 15 | **Chẩn đoán** | Đọc đúng đường cong (underfit / overfit / chưa hội tụ / LR quá cao / pipeline hỏng) và có ảnh lỗi trên val. Giả thuyết cụ thể, kiểm được. |
| 30 | **Kỹ thuật** | ≥ 3 kỹ thuật, mỗi cái nối với một giả thuyết; mỗi run đổi một thứ; kết quả ghi trung thực, kể cả thất bại; giải thích vì sao có tác dụng hoặc không. Biết chi phí (phút GPU). |
| 25 | **So sánh công bằng** | ≥ 2 seed ghép cặp cho baseline và kỹ thuật chốt; báo hiệu từng cặp và khoảng min–max (2–4 cặp) hoặc CI bootstrap (từ 5 cặp), đọc đúng ("chưa đủ bằng chứng" ≠ "bằng nhau"); kiểm thêm một metric thứ hai (vd. recall) để không đổi cái này lấy cái kia; ngưỡng (nếu có) chọn trên val; test đo một lần sau khi chốt. |
| 15 | **Report, chạy lại được** | REPORT đủ mục, có hình; log của mọi run trong bảng; người khác chạy theo mục 9 ra được số tương tự. |
| +10 | **Sâu hơn** | ≥ 3 seed; learning curve (mAP theo số ảnh train); tune có kế hoạch ngân sách (sàng lọc rồi xác nhận); kỹ thuật ngoài menu đọc từ paper/docs; export + đo ms/ảnh và recall sau INT8. |

**Trần 50 điểm** nếu:
- dùng test để chọn epoch, ngưỡng, kỹ thuật hay seed;
- số trong report không có log tương ứng hoặc không chạy lại ra được;
- "kỹ thuật tốt nhất" chỉ dựa trên một run, không có baseline cùng seed.

**Gợi ý cho người chấm:** đọc mục 3, 4, 5 trước; rồi mở `runs/` để đối chiếu vài con số; cuối cùng mới đọc code.

Đối chiếu các tệp bằng chứng theo [hướng dẫn nộp](SUBMISSION.md).
