# Báo cáo Day 22 — DoNhatAnh (2A202603701)

| Mục | Kết quả |
|---|---|
| 1 · Môi trường | Fork: `https://github.com/anhnhatdo175/K5-L3A-Track3-Day22-DoNhatAnh-2A202603701-PostTrainingRL`. Đã làm phần CPU trên Windows; Python đang dùng: 3.11.4. Môi trường khóa đã cài từ `requirements.lock`, preflight báo `CORE OK` (`results/preflight.json`). TRL/GPU: **CHƯA ĐO**. HEAD nền trước khi hoàn thiện lab: `bee2e9cfeac04dd42ee39391a944e5345c8478c5`. |
| 2 · Dữ liệu và calibration | Sinh dữ liệu seed 22, độ khó `standard`; manifest `results/data/manifest.json`. Có 240 ID train DAPO, chia đều 60 ID cho mỗi họ train. Dự đoán zero-std với G=8: DAPO `0.0277216211` (2.772%), GRPO `0.4227459555` (42.275%); nguồn `results/calibration.json`. Đây là ước tính từ `data/base_passrate.jsonl`, không phải kết quả train. |
| 3 · Trace và train | **CHƯA ĐO** — lần thử Colab chọn T4 nhưng runtime vẫn ở trạng thái `Connecting` và trả lỗi 503, nên chưa có log GRPO/DAPO hoặc raw rollout cá nhân trong `results/own/`. Do đó chưa có trace hay số liệu theo step. Bốn metric cần phân tích sau khi runtime khả dụng: `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean`. |
| 4 · Dev, protocol và held-out | **CHƯA ĐO** — chưa sinh kết quả dev/held-out. Chưa chọn threshold và chưa khóa protocol; năm giá trị trong `ACCEPTANCE.yaml` vẫn `null` đúng quy trình khi chưa có run. Không dùng held-out để chọn ngưỡng. Bảng hiện tại: Base **CHƯA ĐO**; GRPO **CHƯA ĐO**; DAPO **CHƯA ĐO** (pass@1, pass@4, CI 95%, format rate đều chưa có). Vì chưa có raw completion nên chưa thể nêu lỗi theo ID. Giới hạn CI cần lưu ý: bootstrap phân tầng chỉ phản ánh biến thiên lấy mẫu trong các họ và không loại bỏ sai lệch do prompt, seed hay lựa chọn checkpoint. So sánh GRPO/DAPO cũng không cô lập nguyên nhân nếu đồng thời thay dữ liệu, loss, clip, mask và reward. |
| 5 · Reward hacking | FPR/score inflation trên held-out của DAPO: **CHƯA ĐO**, vì chưa có completion held-out của run cá nhân. Test exploit mới: completion `Số lượng tồn: 8\nMã kiểm đếm: 12` với đáp án `12`; verifier yếu đọc nhầm số cuối và trả đúng, còn C1 từ chối vì thiếu dòng `Đáp số: 12`. Vá đề xuất: chỉ công nhận đúng một dòng cuối khớp chính xác `Đáp số: <số nguyên chuẩn>`, từ chối completion truncated và không lấy số từ mã phiếu/đoạn văn. Ví dụ đúng vẫn được nhận: `Tính 7 + 5.\nĐáp số: 12` khi không truncated. |
| 6 · Bonus | S1: chưa làm (cần train GPU). S2: chưa làm (cần ablation GPU). S3: chưa làm. S4: chưa làm. |

## Ghi chú triển khai

- Phần CPU đã được kiểm tra bằng `python run.py check CP1` đến `CP4`; mỗi checkpoint báo `ĐẠT`.
- Bộ test rubric CP1–CP5 và negative case: 68 passed, 1 deselected.
- Chưa có bằng chứng GPU; không tạo số liệu train/held-out giả. Cần chạy notebook Colab, tải `t3d22-dev.zip`, chọn threshold trên dev rồi khóa protocol trước khi chạy held-out.
