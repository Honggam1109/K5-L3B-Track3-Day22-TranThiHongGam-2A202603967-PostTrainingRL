"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mean(values):
    return math.fsum(values) / len(values)


def _scores(pairs, k_list):
    """Chỉ số của một nhóm cặp (checkpoint, id); mỗi phần tử là list dòng của một id."""
    sampled = [[row for row in rows if not row["greedy"]] for rows in pairs]
    every = [row for rows in pairs for row in rows]
    result = {f"pass_at_{k}": _mean([pass_at_k(len(rows), sum(row["correct"] for row in rows), k)
                                     for rows in sampled]) for k in k_list}
    result.update(
        greedy_accuracy=_mean([row["correct"] for row in every if row["greedy"]]),
        format_rate=_mean([row["formatted"] for row in every]),
        truncation_rate=_mean([row["truncated"] for row in every]),
        mean_length=_mean([row["length"] for row in every]),
    )
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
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
    if (not all(isinstance(value, dict) for value in (a, b, families))
            or not a or not a.keys() == b.keys() == families.keys()
            or not all(isinstance(key, str) and key for key in a)
            or not all(map(_finite, (*a.values(), *b.values())))
            or not all(isinstance(name, str) and name for name in families.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Đầu vào paired_bootstrap không hợp lệ.")
    strata = {}
    for task_id in sorted(a):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    groups = [strata[family] for family in sorted(strata)]
    rng = random.Random(seed)
    means = sorted(
        _mean([group[rng.randrange(len(group))] for group in groups for _ in range(len(group))])
        for _ in range(iters)
    )
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return _mean([delta for group in groups for delta in group]), lo, hi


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
    k_list = tuple(k_list)
    if not all(type(k) is int and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải gồm các int dương không lặp.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    pairs = {}
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("checkpoint", "family", "id"))
                or not all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
                or not all(type(row.get(key)) is int and row[key] >= 0
                           for key in ("sample_idx", "correct", "length"))
                or row["correct"] > 1):
            raise ValueError(f"Schema dòng không hợp lệ: {row!r}")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for key, group in pairs.items():
        greedy = sum(row["greedy"] for row in group)
        sampled = len(group) - greedy
        if (len({row["family"] for row in group}) != 1 or greedy != 1 or sampled < 1
                or len({row["sample_idx"] for row in group}) != len(group)
                or any(k > sampled for k in k_list)):
            raise ValueError(f"Cặp checkpoint và id không đủ mẫu hợp lệ: {key}")
    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        own = [group for key, group in sorted(pairs.items()) if key[0] == checkpoint]
        by_family = {}
        for group in own:
            by_family.setdefault(group[0]["family"], []).append(group)
        result[checkpoint] = _scores(own, k_list) | {
            "by_family": {family: _scores(by_family[family], k_list) for family in sorted(by_family)}
        }
    return result
