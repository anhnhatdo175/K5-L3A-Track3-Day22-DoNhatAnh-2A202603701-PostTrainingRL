"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if (type(n) is not int or type(c) is not int or type(k) is not int
            or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("n, c hoặc k ngoài miền.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or any(not isinstance(task_id, str) or not task_id for task_id in a)
            or any(not _finite_number(value)
                   for value in list(a.values()) + list(b.values()))
            or any(not isinstance(family, str) or not family for family in families.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Đầu vào paired bootstrap không hợp lệ.")
    delta = {task_id: a[task_id] - b[task_id] for task_id in a}
    by_family = {}
    for task_id in sorted(delta):
        by_family.setdefault(families[task_id], []).append(task_id)
    estimate = sum(delta.values()) / len(delta)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        drawn = []
        for family in sorted(by_family):
            ids = by_family[family]
            drawn.extend(delta[ids[rng.randrange(len(ids))]] for _ in ids)
        samples.append(sum(drawn) / len(drawn))
    samples.sort()
    lower = samples[max(0, math.ceil(0.025 * iters) - 1)]
    upper = samples[max(0, math.ceil(0.975 * iters) - 1)]
    return estimate, lower, upper


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple)) or not k_list
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải có các số nguyên dương duy nhất.")
    grouped = {}
    seen_samples = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi completion phải là dict.")
        checkpoint, family, task_id = row.get("checkpoint"), row.get("family"), row.get("id")
        sample_idx, greedy = row.get("sample_idx"), row.get("greedy")
        if (not isinstance(checkpoint, str) or not checkpoint or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id or type(sample_idx) is not int
                or sample_idx < 0 or type(greedy) is not bool
                or type(row.get("formatted")) is not bool or type(row.get("truncated")) is not bool
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or type(row.get("length")) is not int or row["length"] < 0):
            raise ValueError("Schema completion hoặc giá trị không hợp lệ.")
        key = (checkpoint, task_id, sample_idx)
        if key in seen_samples:
            raise ValueError("sample_idx bị lặp trong checkpoint/id.")
        seen_samples.add(key)
        item = grouped.setdefault(checkpoint, {}).setdefault(
            task_id, {"family": family, "rows": []})
        if item["family"] != family:
            raise ValueError("Một ID không thể thuộc nhiều họ.")
        item["rows"].append(row)

    def calculate(id_items):
        pass_values = {k: [] for k in k_list}
        greedy_correct = []
        all_rows = []
        for item in id_items:
            entries = item["rows"]
            regular = [row for row in entries if not row["greedy"]]
            greedy_rows = [row for row in entries if row["greedy"]]
            if not regular or len(greedy_rows) != 1:
                raise ValueError("Mỗi ID cần mẫu thường và đúng một mẫu greedy.")
            if any(k > len(regular) for k in k_list):
                raise ValueError("k không được lớn hơn số mẫu thường.")
            correct = sum(row["correct"] for row in regular)
            for k in k_list:
                pass_values[k].append(pass_at_k(len(regular), correct, k))
            greedy_correct.append(greedy_rows[0]["correct"])
            all_rows.extend(entries)
        result = {f"pass_at_{k}": sum(values) / len(values)
                  for k, values in pass_values.items()}
        result.update(
            greedy_accuracy=sum(greedy_correct) / len(greedy_correct),
            format_rate=sum(row["formatted"] for row in all_rows) / len(all_rows),
            truncation_rate=sum(row["truncated"] for row in all_rows) / len(all_rows),
            mean_length=sum(row["length"] for row in all_rows) / len(all_rows),
        )
        return result

    summaries = {}
    for checkpoint in sorted(grouped):
        by_id = grouped[checkpoint]
        result = calculate(list(by_id.values()))
        families = {}
        for family in sorted({item["family"] for item in by_id.values()}):
            family_items = [item for item in by_id.values() if item["family"] == family]
            families[family] = calculate(family_items)
        result["by_family"] = families
        summaries[checkpoint] = result
    return summaries
