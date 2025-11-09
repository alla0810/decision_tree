import os
from submission import Solution


def parse_split_info_file(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    split_dim = int(lines[0])
    split_point = float(lines[1])
    rows = lines[2:]

    raw = []
    max_dim = -1
    for line in rows:
        parts = line.split()
        label = int(parts[0])
        feats = {}
        for p in parts[1:]:
            idx, val = p.split(":")
            feats[int(idx)] = float(val)
            max_dim = max(max_dim, int(idx))
        raw.append((label, feats))

    n_features = max_dim + 1
    data = []
    labels = []
    for label, feats in raw:
        vec = [0.0] * n_features
        for i, v in feats.items():
            vec[i] = v
        data.append(vec)
        labels.append(label)

    return data, labels, split_dim, split_point


def read_expected_output(path):
    with open(path, "r") as f:
        line = f.readline().strip()
        return float(line)


def run_case(input_file, output_file):
    data, labels, split_dim, split_point = parse_split_info_file(input_file)
    expected = read_expected_output(output_file)

    sol = Solution()
    result = sol.split_info(data, labels, split_dim, split_point)

    print(f"Testing {input_file} → Expected {expected}, Got {result}")
    diff = abs(result - expected)
    if diff < 1e-3:
        print("✅ PASS\n")
    else:
        print(f"❌ FAIL (diff={diff})\n")


if __name__ == "__main__":
    base_dir = "./split_info"
    cases = [
        ("input00.txt", "output00.txt"),
        ("input01.txt", "output01.txt"),
    ]

    for inp, out in cases:
        input_path = os.path.join(base_dir, inp)
        output_path = os.path.join(base_dir, out)
        run_case(input_path, output_path)