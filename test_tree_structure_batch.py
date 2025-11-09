import os
from submission import Solution, Node


def parse_tree_input(path):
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
        return [], []

    num_features = max_dim + 1
    data = []
    labels = []

    for label, feats in raw_rows:
        vec = [0.0] * num_features
        for i, v in feats.items():
            vec[i] = v
        data.append(vec)
        labels.append(label)

    return data, labels


def preorder(node: Node, out_list):
    if node is None:
        return
    out_list.append(node)
    preorder(node.left, out_list)
    preorder(node.right, out_list)


def inorder(node: Node, out_list):
    if node is None:
        return
    inorder(node.left, out_list)
    out_list.append(node)
    inorder(node.right, out_list)


def format_nodes(nodes):
    parts = []
    for n in nodes:
        parts.append(
            "{split_dim: %d, split_point: %.4f, label: %d}" %
            (n.split_dim, n.split_point, n.label)
        )
    return "".join(parts)


def read_expected(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    if len(lines) < 2:
        raise ValueError("Invalid output file format: " + path)
    return lines[0], lines[1]


def run_case(input_path, output_path):
    train_X, train_y = parse_tree_input(input_path)
    exp_pre, exp_in = read_expected(output_path)

    sol = Solution()
    sol.fit(train_X, train_y)

    pre_nodes = []
    in_nodes = []
    preorder(sol.root, pre_nodes)
    inorder(sol.root, in_nodes)

    got_pre = format_nodes(pre_nodes)
    got_in = format_nodes(in_nodes)

    print(f"Testing {input_path}")
    ok_pre = (got_pre == exp_pre)
    ok_in = (got_in == exp_in)

    if ok_pre and ok_in:
        print("✅ PASS (preorder & inorder all match)\n")
    else:
        print("❌ FAIL")
        if not ok_pre:
            print("  preorder mismatch:")
            print("    expected:", exp_pre)
            print("    got     :", got_pre)
        if not ok_in:
            print("  inorder mismatch:")
            print("    expected:", exp_in)
            print("    got     :", got_in)
        print()


if __name__ == "__main__":
    base_dir = "./tree_structure"
    cases = [
        ("input00.txt", "output00.txt"),
        ("input01.txt", "output01.txt"),
    ]

    for inp, out in cases:
        input_path = os.path.join(base_dir, inp)
        output_path = os.path.join(base_dir, out)
        run_case(input_path, output_path)