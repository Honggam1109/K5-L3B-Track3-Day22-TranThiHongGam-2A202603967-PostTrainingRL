"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and all(type(row.get(key)) is bool for key in ("label", "truncated"))
        and all(isinstance(row.get(key), str) for key in ("text", "answer")) for row in rows
    ):
        raise ValueError("Mỗi dòng cần label, truncated (bool) và text, answer (str).")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("checkpoint"), str) and type(row.get("greedy")) is bool
        for row in rows
    ):
        raise ValueError("Mỗi dòng cần checkpoint (str) và greedy (bool).")
    deltas, families, seen = {}, {}, set()
    for row in rows:
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (not all(isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or type(row.get("sample_idx")) is not int or type(row.get("truncated")) is not bool):
            raise ValueError(f"Dòng đánh giá thiếu trường hoặc sai kiểu: {row!r}")
        key = (row["id"], row["sample_idx"])
        if key in seen or families.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError(f"Mẫu bị lặp hoặc ID thuộc nhiều họ: {key}")
        seen.add(key)
        deltas.setdefault(row["id"], []).append(
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = {}
    for task_id, values in deltas.items():
        by_family.setdefault(families[task_id], []).append(math.fsum(values) / len(values))
    return {family: math.fsum(by_family[family]) / len(by_family[family]) for family in sorted(by_family)}
