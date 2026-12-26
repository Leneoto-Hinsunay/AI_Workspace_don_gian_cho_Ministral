Quy trình gọi công cụ

1. `launch.py` truyền các định nghĩa hàm dưới dạng lược đồ JSON vào mẫu hội thoại đã được cấu hình.
2. Đầu ra từ mô hình Ministral, với định dạng `[TOOL_CALLS]name[ARGS]{...}`, được phân tích cú pháp thành các lệnh gọi công cụ.
3. `Agent` chỉ thực thi các công cụ đã được đăng ký một cách tường minh.
4. Kết quả từ các công cụ được trả về cho mô hình; vòng lặp kết thúc khi mô hình phản hồi bằng văn bản thông thường hoặc đạt đến giới hạn số bước đã thiết lập.
5. Các lượt thực thi của Agent và các điểm kiểm tra theo từng bước được lưu trữ trong tệp `state/agent-runtime.db`.

Lịch sử trò chuyện thông thường của ứng dụng vẫn được lưu giữ trong thư mục `state/sessions/` dưới định dạng JSONL. Cơ sở dữ liệu runtime này tách biệt với tệp `state/agent.db` cũ và không ghi đè lên tệp đó.

Các hạn chế quan trọng

Bubblewrap đóng vai trò là ranh giới cách ly ở cấp độ nhân hệ điều hành (kernel) chứ không phải là một máy ảo. Hãy luôn cập nhật nhân hệ điều hành của máy thật và Bubblewrap. Theo thiết kế, môi trường sandbox này không cho phép truy cập vào thư mục chính, mạng, các thiết bị hoặc các đường dẫn tùy ý trên máy thật. Một chương trình nếu cần thêm các thư viện hệ thống hoặc các đường dẫn dữ liệu khác có thể sẽ không hoạt động cho đến khi những thành phần đó được bổ sung một cách chủ đích vào cấu hình của sandbox.

Mô hình AI, bộ mã hóa văn bản và Weaviate là các thành phần phụ thuộc bên ngoài trong quá trình thực thi. Việc suy luận và tích hợp thực tế cần được kiểm thử trên máy đích với các tệp mô hình và dịch vụ cục bộ đã được cấu hình sẵn.
