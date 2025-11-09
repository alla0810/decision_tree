import os
from submission import Solution


def parse_classification_file(path):
    raw_rows = []
    max_dim = -1

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            label = int(parts[0])
            feats = {}
            for p in parts[1:]:
                idx_str, val_str = p.split(":")
                idx = int(idx_str)
                val = float(val_str)
                feats[idx] = val
                if idx > max_dim:
                    max_dim = idx
            raw_rows.append((label, feats))

    if max_dim < 0:
        return [], [], []

    num_features = max_dim + 1

    train_data = []
    train_label = []
    test_data = []

    for label, feats in raw_rows:
        vec = [0.0] * num_features
        for i, v in feats.items():
            vec[i] = v
        if label == -1:
            test_data.append(vec)
        else:
            train_data.append(vec)
            train_label.append(label)

    return train_data, train_label, test_data


def read_expected_labels(path):
    expected = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                expected.append(int(line))
    return expected


def run_case(input_path, output_path):
    train_X, train_y, test_X = parse_classification_file(input_path)
    expected = read_expected_labels(output_path)

    sol = Solution()
    preds = sol.classify(train_X, train_y, test_X)

    print(f"Testing {input_path}")
    print(f"  #train = {len(train_X)}, #test = {len(test_X)}")
    print(f"  expected labels: {len(expected)}, predicted: {len(preds)}")

    if len(preds) != len(expected):
        print("❌ FAIL (length mismatch)")
        return

    correct = sum(int(p == e) for p, e in zip(preds, expected))
    if correct == len(expected):
        print("✅ PASS (all correct)\n")
    else:
        print(f"❌ FAIL ({correct}/{len(expected)} correct)")
        print("  first differences (pred, expected):")
        for i, (p, e) in enumerate(zip(preds, expected)):
            if p != e:
                print(f"   idx {i}: got {p}, expected {e}")
                if i > 10:
                    break
        print()


if __name__ == "__main__":
    base_dir = "./classification"
    cases = [
        ("input00.txt", "output00.txt"),
        ("input01.txt", "output01.txt"),
    ]

    for inp, out in cases:
        input_path = os.path.join(base_dir, inp)
        output_path = os.path.join(base_dir, out)
        run_case(input_path, output_path)