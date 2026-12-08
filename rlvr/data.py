"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from .prompting import prompt_hash

_TOKEN = re.compile(r"\s+|[0-9]+|[-+*()]")


def _tokenize(expr):
    tokens, position = [], 0
    while position < len(expr):
        match = _TOKEN.match(expr, position)
        if not match:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {expr!r}")
        if not match.group().isspace():
            tokens.append((match.group(), match.start()))
        position = match.end()
    return tokens


def _passrate_index(passrates):
    """Kiểm tra bảng calibration và trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    index = {}
    for row in passrates:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                or type(row.get("c")) is not int or not 0 <= row["c"] <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError(f"Dòng calibration không hợp lệ: {row!r}")
        if row["id"] in index:
            raise ValueError(f"ID bị trùng: {row['id']}")
        index[row["id"]] = row
    return index


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize(expr)
    cursor = 0

    def peek():
        return tokens[cursor][0] if cursor < len(tokens) else None

    def advance():
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError(f"Biểu thức thiếu toán hạng: {expr!r}")
        cursor += 1
        return tokens[cursor - 1]

    def combine(op, left, right):
        if op in "+*":
            left, right = sorted((left, right))
        return f"({left}{op}{right})"

    def factor():
        token, start = advance()
        if token == "(":
            node = additive()
            if advance()[0] != ")":
                raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
            return node
        if token == "-":
            digits, position = advance()
            # Dấu âm chỉ được đứng liền trước literal.
            if not digits.isdigit() or position != start + 1:
                raise ValueError(f"Dấu âm không liền trước literal: {expr!r}")
            return str(-int(digits))
        if token.isdigit():
            return str(int(token))
        raise ValueError(f"Cú pháp sai: {expr!r}")

    def multiplicative():
        node = factor()
        while peek() == "*":
            advance()
            node = combine("*", node, factor())
        return node

    def additive():
        node = multiplicative()
        while peek() in ("+", "-"):
            op = advance()[0]
            node = combine(op, node, multiplicative())
        return node

    try:
        result = additive()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error
    if cursor != len(tokens):
        raise ValueError(f"Thừa ký hiệu sau biểu thức: {expr!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    entries = []
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family"))
                or not isinstance(row.get("expr"), str)
                or not isinstance(row.get("prompt"), list)
                or not all(isinstance(message, dict) and isinstance(message.get("role"), str)
                           and isinstance(message.get("content"), str) for message in row["prompt"])
                or row.get("split") not in ("train_pool", "dev", "heldout")):
            raise ValueError(f"Dòng sai cấu trúc: {row!r}")
        split = "heldout" if row["family"] in heldout_families else row["split"]
        if split == "heldout" and row["family"] not in heldout_families:
            raise ValueError(f"Họ ngoài held-out phải có split train_pool hoặc dev: {row['id']}")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(row["prompt"])
        except TypeError as error:
            raise ValueError(f"Dòng không chuyển được thành JSON: {row['id']}") from error
        order = (row["id"], priority[split], canonical)
        entries.append((order, split, row, (row["id"], digest, expr_fingerprint(row["expr"]))))
    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen = (set(), set(), set())
    for _, split, row, keys in sorted(entries, key=lambda entry: entry[0]):
        if any(key in group for key, group in zip(keys, seen)):
            continue
        for key, group in zip(keys, seen):
            group.add(key)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0 or not 0 <= lo <= hi <= 8
            or type(per_family) is not bool):
        raise ValueError("Tham số chọn ID ngoài miền.")
    rows = _passrate_index(passrates).values()
    eligible = sorted((row for row in rows if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    selected, turn = [], 0
    while len(selected) < n:
        for family in sorted(queues):
            if turn < len(queues[family]) and len(selected) < n:
                selected.append(queues[family][turn])
        turn += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    index = _passrate_index(passrates)
    zero_std_prob(0, G)  # kiểm tra miền G kể cả khi ids rỗng
    if (not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids)
            or len(set(ids)) != len(ids) or any(task_id not in index for task_id in ids)):
        raise ValueError("ids phải là list ID không lặp và có trong passrates.")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(index[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
