# Mã hóa âm thanh bằng mạng neural dùng lượng tử hóa vector dư (RVQ)

Bài tập lớn – Trường Điện – Điện tử, Đại học Bách khoa Hà Nội. Codec thoại 16 kHz kiểu SoundStream/EnCodec, cài đặt và phân tích bằng MATLAB.

- Báo cáo: [`report/main.pdf`](report/main.pdf) (nguồn LaTeX trong `report/`)
- Báo cáo dạng bài báo IEEE, 6 trang: [`report_ieee/main.pdf`](report_ieee/main.pdf) (nguồn LaTeX trong `report_ieee/`)
- Slide: [`slides/RVQ_bao_cao_tien_do_v3.pptx`](slides/RVQ_bao_cao_tien_do_v3.pptx)
- Code: `src/baseline/` (RVQ cổ điển, codec MLP thu nhỏ, thí nghiệm huấn luyện từng bước)
- Phân công và cách đóng góp: [`TASKS.md`](TASKS.md)
- Lệnh build và kiến trúc: [`CLAUDE.md`](CLAUDE.md)

Dữ liệu LibriSpeech không có trong repo: tải `dev-clean` từ <https://www.openslr.org/12> và giải nén vào `data/librispeech/`.

Hình trong báo cáo được vẽ mới (TikZ/PGFPlots) hoặc sinh từ kết quả tự chạy; một số hình kiến trúc lấy từ bài báo gốc có ghi nguồn ngay dưới hình.
