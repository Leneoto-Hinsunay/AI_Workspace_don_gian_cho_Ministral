Quy trình gọi công cụ

1. `launch.py` truyền các định nghĩa hàm dưới dạng lược đồ JSON (JSON-schema) vào mẫu hội thoại (chat template) đã được cấu hình.
2. Đầu ra từ mô hình Ministral, với định dạng `[TOOL_CALLS]name[ARGS]{...}`, được phân tích cú pháp thành các lệnh gọi công cụ.
3. `Agent` chỉ thực thi các công cụ đã được đăng ký một cách tường minh.
4. Kết quả từ các công cụ được trả về cho mô hình; vòng lặp kết thúc khi mô hình phản hồi bằng văn bản thông thường hoặc đạt đến giới hạn số bước (step limit) đã thiết lập.
5. Các lượt thực thi của Agent và các điểm kiểm tra (checkpoint) theo từng bước được lưu trữ trong tệp `state/agent-runtime.db`.

Lịch sử trò chuyện thông thường của ứng dụng vẫn được lưu giữ trong thư mục `state/sessions/` dưới định dạng JSONL. Cơ sở dữ liệu runtime này tách biệt với tệp `state/agent.db` cũ và không ghi đè lên tệp đó.
